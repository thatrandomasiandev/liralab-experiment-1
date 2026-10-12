import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
import itertools
import tqdm
import copy
import scipy.stats as st
import os
import time

from scipy.stats import norm

# Original BPref hardcodes CUDA; select a usable device for local Apple Silicon / CPU setups.
if torch.cuda.is_available():
    device = 'cuda'
elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

def gen_net(in_size=1, out_size=1, H=128, n_layers=3, activation='tanh'):
    net = []
    for i in range(n_layers):
        net.append(nn.Linear(in_size, H))
        net.append(nn.LeakyReLU())
        in_size = H
    net.append(nn.Linear(in_size, out_size))
    if activation == 'tanh':
        net.append(nn.Tanh())
    elif activation == 'sig':
        net.append(nn.Sigmoid())
    else:
        net.append(nn.ReLU())

    return net

def KCenterGreedy(obs, full_obs, num_new_sample):
    selected_index = []
    current_index = list(range(obs.shape[0]))
    new_obs = obs
    new_full_obs = full_obs
    start_time = time.time()
    for count in range(num_new_sample):
        dist = compute_smallest_dist(new_obs, new_full_obs)
        max_index = torch.argmax(dist)
        max_index = max_index.item()
        
        if count == 0:
            selected_index.append(max_index)
        else:
            selected_index.append(current_index[max_index])
        current_index = current_index[0:max_index] + current_index[max_index+1:]
        
        new_obs = obs[current_index]
        new_full_obs = np.concatenate([
            full_obs, 
            obs[selected_index]], 
            axis=0)
    return selected_index

def compute_smallest_dist(obs, full_obs):
    obs = torch.from_numpy(obs).float()
    full_obs = torch.from_numpy(full_obs).float()
    batch_size = 100
    with torch.no_grad():
        total_dists = []
        for full_idx in range(len(obs) // batch_size + 1):
            full_start = full_idx * batch_size
            if full_start < len(obs):
                full_end = (full_idx + 1) * batch_size
                dists = []
                for idx in range(len(full_obs) // batch_size + 1):
                    start = idx * batch_size
                    if start < len(full_obs):
                        end = (idx + 1) * batch_size
                        dist = torch.norm(
                            obs[full_start:full_end, None, :].to(device) - full_obs[None, start:end, :].to(device), dim=-1, p=2
                        )
                        dists.append(dist)
                dists = torch.cat(dists, dim=1)
                small_dists = torch.torch.min(dists, dim=1).values
                total_dists.append(small_dists)
                
        total_dists = torch.cat(total_dists)
    return total_dists.unsqueeze(1)

class RewardModel:
    def __init__(self, ds, da, 
                 ensemble_size=3, lr=3e-4, mb_size = 128, size_segment=1, 
                 env_maker=None, max_size=100, activation='tanh', capacity=5e5,  
                 large_batch=1, label_margin=0.0, 
                 teacher_beta=-1, teacher_gamma=1, 
                 teacher_eps_mistake=0, 
                 teacher_eps_skip=0, 
                 teacher_eps_equal=0,
                 val_fraction=0.0,
                 fixed_ref_size=0,
                 rm_init_bias=0.0,
                 log_teacher_acc=False,
                 teacher_mode='default',
                 target_acc=0.8,
                 rime=False,
                 rime_threshold_variance='kl',
                 rime_threshold_alpha=0.5,
                 rime_threshold_beta_init=3.0,
                 rime_threshold_beta_min=1.0,
                 rime_k=60,
                 rime_flipping_tau=0.001,
                 oracle_filter=False,
                 flap=False,
                 flap_z=1.64,
                 flap_folds=5,
                 flap_mode='full',
                 flap_damping_rule='trace_frac',
                 flap_damping_frac=1e-3,
                 flap_damping_floor=1e-6,
                 flap_damping_value=1e-3,
                 flap_comparator='none',
                 flap_seed=0,
                 flap_fold_steps=200,
                 flap_fold_lr=3e-4,
                 flap_bound='bernstein_cs',
                 qpa=False,
                 qpa_n=10,
                 enslcb=False,
                 mcp=False,
                 mcp_alpha=8.0,
                 mcp_original_concat=True):
        
        # train data is trajectories, must process to sa and s..   
        self.ds = ds
        self.da = da
        self.de = ensemble_size
        self.lr = lr
        self.ensemble = []
        self.paramlst = []
        self.opt = None
        self.model = None
        self.max_size = max_size
        self.activation = activation
        self.size_segment = size_segment
        self.rm_init_bias = float(rm_init_bias)
        
        self.capacity = int(capacity)
        self.buffer_seg1 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.buffer_seg2 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.buffer_label = np.empty((self.capacity, 1), dtype=np.float32)
        self.buffer_r_seg1 = np.empty((self.capacity, 1), dtype=np.float32)
        self.buffer_r_seg2 = np.empty((self.capacity, 1), dtype=np.float32)
        self.buffer_index = 0
        self.buffer_full = False

        # Held-out preference buffer (never used by train_reward*).
        self.val_fraction = float(val_fraction)
        self.val_capacity = self.capacity
        self.val_seg1 = np.empty((self.val_capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.val_seg2 = np.empty((self.val_capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.val_label = np.empty((self.val_capacity, 1), dtype=np.float32)
        self.val_r_seg1 = np.empty((self.val_capacity, 1), dtype=np.float32)
        self.val_r_seg2 = np.empty((self.val_capacity, 1), dtype=np.float32)
        self.val_index = 0
        self.val_full = False

        # Fixed reference set: oracle-labeled once, rescored at every RM update.
        self.fixed_ref_size = int(fixed_ref_size)
        self.fixed_ref_ready = False
        self.fixed_ref_seg1 = None
        self.fixed_ref_seg2 = None
        self.fixed_ref_label = None
                
        self.construct_ensemble()
        self.inputs = []
        self.targets = []
        self.raw_actions = []
        self.img_inputs = []
        self.mb_size = mb_size
        self.origin_mb_size = mb_size
        self.train_batch_size = 128
        self.CEloss = nn.CrossEntropyLoss()
        self.running_means = []
        self.running_stds = []
        self.best_seg = []
        self.best_label = []
        self.best_action = []
        self.large_batch = large_batch
        
        # new teacher
        self.teacher_beta = teacher_beta
        self.teacher_gamma = teacher_gamma
        self.teacher_eps_mistake = teacher_eps_mistake
        self.teacher_eps_equal = teacher_eps_equal
        self.teacher_eps_skip = teacher_eps_skip
        self.teacher_thres_skip = 0
        self.teacher_thres_equal = 0
        self.log_teacher_acc = bool(log_teacher_acc)
        self.teacher_mode = str(teacher_mode) if teacher_mode is not None else 'default'
        self.target_acc = float(target_acc)
        self._reset_teacher_acc_batch()
        self._teacher_cum_n = 0
        self._teacher_cum_correct = 0
        self._teacher_cum_ties = 0
        self._teacher_cum_flipped = 0
        self.last_teacher_beta_t = float('nan')
        
        self.label_margin = label_margin
        self.label_target = 1 - 2*self.label_margin
        self.rime = bool(rime)
        self.rime_threshold_variance = str(rime_threshold_variance)
        self.rime_alpha = float(rime_threshold_alpha)
        self.rime_beta_init = float(rime_threshold_beta_init)
        self.rime_beta_min = float(rime_threshold_beta_min)
        self.rime_k = float(rime_k)
        self.rime_flipping_tau = float(rime_flipping_tau)
        self.oracle_filter = bool(oracle_filter)
        self.rime_update_step = 0
        self.rime_lr_schedule = None
        self.rime_kl = None
        self.last_rime_log = None
        # FLAP is off unless the flag is set. These assignments do not draw randomness.
        self.flap = bool(flap)
        self.flap_z = float(flap_z)
        self.flap_folds = int(flap_folds)
        self.flap_mode = str(flap_mode)
        self.flap_damping_rule = str(flap_damping_rule)
        self.flap_damping_frac = float(flap_damping_frac)
        self.flap_damping_floor = float(flap_damping_floor)
        self.flap_damping_value = float(flap_damping_value)
        self.flap_comparator = str(flap_comparator)
        self.flap_seed = int(flap_seed)
        self.flap_fold_steps = int(flap_fold_steps)
        self.flap_fold_lr = float(flap_fold_lr)
        self.flap_bound = str(flap_bound)
        if self.flap_bound not in ("bernstein_cs", "normal_z"):
            raise ValueError(
                "flap_bound must be bernstein_cs or normal_z, got %s" % self.flap_bound
            )
        self._flap_state = None
        self._flap_p = None
        self._flap_fold = None
        self.last_flap_log = None
        self.qpa = bool(qpa)
        self.qpa_n = int(qpa_n)
        if self.qpa:
            self.max_size = self.qpa_n
        self.enslcb = bool(enslcb)
        self.mcp = bool(mcp)
        self.mcp_alpha = float(mcp_alpha)
        self.mcp_original_concat = bool(mcp_original_concat)
        if self.rime:
            from nsd.rime import KLRunningStats
            self.rime_kl = KLRunningStats()

    def _reset_teacher_acc_batch(self):
        self._teacher_batch_n = 0
        self._teacher_batch_correct = 0
        self._teacher_batch_ties = 0
        self._teacher_batch_flipped = 0

    @staticmethod
    def _sigmoid(x):
        x = np.clip(np.asarray(x, dtype=np.float64), -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-x))

    @classmethod
    def expected_bt_accuracy(cls, abs_margins, beta):
        """E[acc] = mean σ(β |ΔR|) over non-tied pairs."""
        abs_margins = np.asarray(abs_margins, dtype=np.float64).reshape(-1)
        if abs_margins.size == 0:
            return float('nan')
        return float(np.mean(cls._sigmoid(float(beta) * abs_margins)))

    @classmethod
    def bisect_beta_for_target_acc(cls, abs_margins, target_acc, lo=1e-3, hi=1e3, iters=60):
        """Largest-feasible β via bisection so expected BT acc ≈ target_acc."""
        abs_margins = np.asarray(abs_margins, dtype=np.float64).reshape(-1)
        target = float(target_acc)
        if abs_margins.size == 0:
            return float('nan')
        a_lo = cls.expected_bt_accuracy(abs_margins, lo)
        a_hi = cls.expected_bt_accuracy(abs_margins, hi)
        if not (a_lo == a_lo and a_hi == a_hi):
            return float('nan')
        if target <= a_lo:
            return float(lo)
        if target >= a_hi:
            return float(hi)
        left, right = float(lo), float(hi)
        for _ in range(int(iters)):
            mid = 0.5 * (left + right)
            if cls.expected_bt_accuracy(abs_margins, mid) < target:
                left = mid
            else:
                right = mid
        return float(0.5 * (left + right))

    def pop_teacher_acc_stats(self):
        """Snapshot + reset per-batch counters; cumulative counters keep growing."""
        n = int(self._teacher_batch_n)
        ties = int(self._teacher_batch_ties)
        correct = int(self._teacher_batch_correct)
        flipped = int(self._teacher_batch_flipped)
        nontie = n - ties
        batch_acc = float(correct / nontie) if nontie > 0 else float('nan')
        cum_n = int(self._teacher_cum_n)
        cum_ties = int(self._teacher_cum_ties)
        cum_correct = int(self._teacher_cum_correct)
        cum_nontie = cum_n - cum_ties
        cum_acc = float(cum_correct / cum_nontie) if cum_nontie > 0 else float('nan')
        stats = {
            'teacher_acc_batch': batch_acc,
            'teacher_acc_cum': cum_acc,
            'teacher_ties': ties,
            'teacher_n_batch': n,
            'teacher_n_flipped': flipped,
            'teacher_beta_t': float(self.last_teacher_beta_t),
        }
        self._reset_teacher_acc_batch()
        return stats

    def _record_teacher_acc(self, labels, rational_labels, tie_mask, n_flipped):
        if not self.log_teacher_acc:
            return
        labels = np.asarray(labels).reshape(-1)
        rational = np.asarray(rational_labels).reshape(-1)
        ties = np.asarray(tie_mask).reshape(-1).astype(bool)
        n = int(labels.shape[0])
        n_ties = int(np.sum(ties))
        nontie = ~ties
        n_correct = int(np.sum((labels == rational) & nontie))
        n_flip = int(n_flipped)
        self._teacher_batch_n += n
        self._teacher_batch_ties += n_ties
        self._teacher_batch_correct += n_correct
        self._teacher_batch_flipped += n_flip
        self._teacher_cum_n += n
        self._teacher_cum_ties += n_ties
        self._teacher_cum_correct += n_correct
        self._teacher_cum_flipped += n_flip
    
    def softXEnt_loss(self, input, target):
        logprobs = torch.nn.functional.log_softmax (input, dim = 1)
        return  -(target * logprobs).sum() / input.shape[0]
    
    def change_batch(self, new_frac):
        self.mb_size = int(self.origin_mb_size*new_frac)
    
    def set_batch(self, new_batch):
        self.mb_size = int(new_batch)
        
    def set_teacher_thres_skip(self, new_margin):
        self.teacher_thres_skip = new_margin * self.teacher_eps_skip
        
    def set_teacher_thres_equal(self, new_margin):
        self.teacher_thres_equal = new_margin * self.teacher_eps_equal
        
    def construct_ensemble(self):
        for i in range(self.de):
            model = nn.Sequential(*gen_net(in_size=self.ds+self.da, 
                                           out_size=1, H=256, n_layers=3, 
                                           activation=self.activation)).float().to(device)
            self.ensemble.append(model)
            self.paramlst.extend(model.parameters())
            
        self.opt = torch.optim.Adam(self.paramlst, lr = self.lr)
        if abs(self.rm_init_bias) > 0:
            self.apply_rm_init_bias(self.rm_init_bias)

    def apply_rm_init_bias(self, bias):
        """Bias layer-1 input weights on the last observation dim (nuisance x_n)."""
        # sa = obs || act; x_n is last obs feature at index ds-1.
        idx = int(self.ds) - 1
        if idx < 0:
            return
        for model in self.ensemble:
            with torch.no_grad():
                # gen_net: first module is Linear
                model[0].weight[:, idx] += float(bias)
            
    def add_data(self, obs, act, rew, done):
        sa_t = np.concatenate([obs, act], axis=-1)
        r_t = rew
        
        flat_input = sa_t.reshape(1, self.da+self.ds)
        r_t = np.array(r_t)
        flat_target = r_t.reshape(1, 1)

        init_data = len(self.inputs) == 0
        if init_data:
            self.inputs.append(flat_input)
            self.targets.append(flat_target)
        elif done:
            self.inputs[-1] = np.concatenate([self.inputs[-1], flat_input])
            self.targets[-1] = np.concatenate([self.targets[-1], flat_target])
            # FIFO
            if len(self.inputs) > self.max_size:
                self.inputs = self.inputs[1:]
                self.targets = self.targets[1:]
            self.inputs.append([])
            self.targets.append([])
        else:
            if len(self.inputs[-1]) == 0:
                self.inputs[-1] = flat_input
                self.targets[-1] = flat_target
            else:
                self.inputs[-1] = np.concatenate([self.inputs[-1], flat_input])
                self.targets[-1] = np.concatenate([self.targets[-1], flat_target])
                
    def add_data_batch(self, obses, rewards):
        num_env = obses.shape[0]
        for index in range(num_env):
            self.inputs.append(obses[index])
            self.targets.append(rewards[index])
        
    def get_rank_probability(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_member(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        
        return np.mean(probs, axis=0), np.std(probs, axis=0)
    
    def get_entropy(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_entropy(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        return np.mean(probs, axis=0), np.std(probs, axis=0)

    def p_hat_member(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        # taking 0 index for probability x_1 > x_2
        return F.softmax(r_hat, dim=-1)[:,0]
    
    def p_hat_entropy(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        ent = F.softmax(r_hat, dim=-1) * F.log_softmax(r_hat, dim=-1)
        ent = ent.sum(axis=-1).abs()
        return ent

    def r_hat_member(self, x, member=-1):
        # the network parameterizes r hat in eqn 1 from the paper
        return self.ensemble[member](torch.from_numpy(x).float().to(device))

    def r_hat(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        if self.flap and self._flap_state is not None:
            corrected = self._flap_corrected(x)
            if np.asarray(x).ndim == 1:
                return np.mean(corrected)
            return corrected
        if self.enslcb:
            return self._enslcb_reward(x, batch=False)
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)
        return np.mean(r_hats)
    
    def r_hat_batch(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        if self.flap and self._flap_state is not None:
            corrected = self._flap_corrected(x)
            return np.asarray(corrected, dtype=np.float64).reshape(-1, 1)
        if self.enslcb:
            return self._enslcb_reward(x, batch=True)
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)

        return np.mean(r_hats, axis=0)

    def _enslcb_reward(self, x, batch):
        import nsd.flap as flap

        corrected = flap.enslcb_reward(self.ensemble, x, z=self.flap_z)
        if batch:
            return np.asarray(corrected, dtype=np.float64).reshape(-1, 1)
        if np.asarray(x).ndim == 1:
            return np.mean(corrected)
        return corrected

    def _flap_corrected(self, x):
        import nsd.flap as flap

        return flap.ensemble_corrected_reward(
            self.ensemble,
            self._flap_state,
            x,
            z=self.flap_z,
            comparator=self.flap_comparator,
            bound=self.flap_bound,
        )

    def _new_flap_member(self):
        return nn.Sequential(*gen_net(
            in_size=self.ds + self.da,
            out_size=1,
            H=256,
            n_layers=3,
            activation=self.activation,
        )).float().to(device)

    def refresh_flap(self, update_index, replay_sa=None):
        """Recompute p, H, v, M, and B_max once after a reward update's last epoch.

        Does nothing when the flag is off. Does not read r_seg except to fill
        the diagnostic column ``diag_rseg_agree``. ``rebuild_s`` is the
        wall-clock of the K-fold fit and the per-member assembly only.
        """
        if not self.flap:
            return
        import nsd.flap as flap

        max_len = self.capacity if self.buffer_full else self.buffer_index
        labels = np.asarray(self.buffer_label[:max_len]).reshape(-1)
        hard = (labels == 0.0) | (labels == 1.0)
        if max_len == 0 or not np.any(hard):
            self.last_flap_log = None
            return
        seg1 = self.buffer_seg1[:max_len]
        seg2 = self.buffer_seg2[:max_len]
        rebuild_start = time.perf_counter()
        posterior = flap.kfold_flip_posterior(
            seg1,
            seg2,
            labels,
            mode=self.flap_mode,
            n_folds=self.flap_folds,
            seed=self.flap_seed,
            build_model=self._new_flap_member,
            steps=self.flap_fold_steps,
            lr=self.flap_fold_lr,
            update_index=int(update_index),
            base_model=self.ensemble[0] if self.flap_mode == "last_layer" else None,
        )
        states = []
        for member in self.ensemble:
            states.append(flap.influence_bundle(
                (seg1, seg2),
                labels,
                posterior.p,
                member,
                damping=self.flap_damping_rule,
                damping_frac=self.flap_damping_frac,
                damping_floor=self.flap_damping_floor,
                damping_value=self.flap_damping_value,
            ))
        rebuild_s = time.perf_counter() - rebuild_start
        self._flap_state = states
        self._flap_p = np.asarray(posterior.p, dtype=np.float64).copy()
        self._flap_fold = np.asarray(posterior.fold_id, dtype=np.int64).copy()
        quant = flap.linear_quantiles(posterior.p[hard])
        traces = [float(np.trace(state.H)) for state in states]
        conds = [float(np.linalg.cond(state.H)) for state in states]
        penalty_q = np.full(3, np.nan)
        frac = float("nan")
        sample = self._flap_replay_sample(replay_sa, int(update_index))
        if sample is not None and sample.shape[0] > 0:
            penalty, raw = flap.ensemble_flap_penalty(
                self.ensemble, states, sample, z=self.flap_z, bound=self.flap_bound
            )
            penalty_q = flap.linear_quantiles(penalty)
            frac = float(np.mean(penalty > np.abs(raw)))
        self.last_flap_log = {
            "eps_hat": float(posterior.eps),
            "p_q10": float(quant[0]),
            "p_q50": float(quant[1]),
            "p_q90": float(quant[2]),
            "H_trace": float(np.mean(traces)),
            "H_cond": float(np.mean(conds)),
            "penalty_q10": float(penalty_q[0]),
            "penalty_q50": float(penalty_q[1]),
            "penalty_q90": float(penalty_q[2]),
            "frac_penalty_gt_abs_r": frac,
            "diag_rseg_agree": self._diag_rseg_agree(max_len),
            "rebuild_s": float(rebuild_s),
        }

    def _flap_replay_sample(self, replay_sa, update_index):
        if replay_sa is None:
            return None
        rows = np.asarray(replay_sa)
        if rows.ndim != 2 or rows.shape[0] == 0:
            return None
        cap = 1024
        if rows.shape[0] <= cap:
            return rows
        generator = np.random.Generator(
            np.random.PCG64(self.flap_seed + 1000003 * (int(update_index) + 1))
        )
        take = generator.choice(rows.shape[0], size=cap, replace=False)
        return rows[take]

    def _diag_rseg_agree(self, max_len):
        """Fraction of hard pairs whose ensemble sums agree with r_seg. Not a target."""
        labels = np.asarray(self.buffer_label[:max_len]).reshape(-1)
        r1 = np.asarray(self.buffer_r_seg1[:max_len], dtype=np.float64).reshape(-1)
        r2 = np.asarray(self.buffer_r_seg2[:max_len], dtype=np.float64).reshape(-1)
        hard = (labels == 0.0) | (labels == 1.0)
        valid = hard & np.isfinite(r1) & np.isfinite(r2) & (r1 != r2)
        if not np.any(valid):
            return float("nan")
        s0 = np.zeros(max_len, dtype=np.float64)
        s1 = np.zeros(max_len, dtype=np.float64)
        seg1 = self.buffer_seg1[:max_len]
        seg2 = self.buffer_seg2[:max_len]
        flat1 = seg1.reshape(-1, seg1.shape[-1])
        flat2 = seg2.reshape(-1, seg2.shape[-1])
        length = seg1.shape[1]
        for member in range(self.de):
            with torch.no_grad():
                a = self.r_hat_member(flat1, member=member).detach().cpu().numpy().reshape(max_len, length)
                b = self.r_hat_member(flat2, member=member).detach().cpu().numpy().reshape(max_len, length)
            s0 += a.sum(axis=1)
            s1 += b.sum(axis=1)
        s0 /= self.de
        s1 /= self.de
        prefer_second = s1 > s0
        true_second = r2 > r1
        return float(np.mean(prefer_second[valid] == true_second[valid]))
    
    def save(self, model_dir, step):
        for member in range(self.de):
            torch.save(
                self.ensemble[member].state_dict(), '%s/reward_model_%s_%s.pt' % (model_dir, step, member)
            )
            
    def load(self, model_dir, step):
        for member in range(self.de):
            self.ensemble[member].load_state_dict(
                torch.load('%s/reward_model_%s_%s.pt' % (model_dir, step, member))
            )

    def dump_preference_buffer_npz(self, path, step):
        """Save filled train/val preference segments for offline null-space probes."""
        max_len = self.capacity if self.buffer_full else self.buffer_index
        val_len = self.val_capacity if self.val_full else self.val_index
        if not (self.flap and self._flap_p is not None):
            np.savez_compressed(
                path,
                step=np.int64(step),
                buffer_seg1=self.buffer_seg1[:max_len].copy(),
                buffer_seg2=self.buffer_seg2[:max_len].copy(),
                buffer_label=self.buffer_label[:max_len].copy(),
                r_seg1=self.buffer_r_seg1[:max_len].copy(),
                r_seg2=self.buffer_r_seg2[:max_len].copy(),
                buffer_index=np.int64(max_len),
                buffer_full=np.bool_(self.buffer_full),
                val_seg1=self.val_seg1[:val_len].copy(),
                val_seg2=self.val_seg2[:val_len].copy(),
                val_label=self.val_label[:val_len].copy(),
                val_r_seg1=self.val_r_seg1[:val_len].copy(),
                val_r_seg2=self.val_r_seg2[:val_len].copy(),
                val_index=np.int64(val_len),
                val_full=np.bool_(self.val_full),
            )
            return
        p_i = np.zeros(max_len, dtype=np.float64)
        fold_i = np.full(max_len, -1, dtype=np.int64)
        take = min(max_len, int(self._flap_p.shape[0]))
        p_i[:take] = self._flap_p[:take]
        fold_i[:take] = self._flap_fold[:take]
        np.savez_compressed(
            path,
            step=np.int64(step),
            buffer_seg1=self.buffer_seg1[:max_len].copy(),
            buffer_seg2=self.buffer_seg2[:max_len].copy(),
            buffer_label=self.buffer_label[:max_len].copy(),
            r_seg1=self.buffer_r_seg1[:max_len].copy(),
            r_seg2=self.buffer_r_seg2[:max_len].copy(),
            buffer_index=np.int64(max_len),
            buffer_full=np.bool_(self.buffer_full),
            val_seg1=self.val_seg1[:val_len].copy(),
            val_seg2=self.val_seg2[:val_len].copy(),
            val_label=self.val_label[:val_len].copy(),
            val_r_seg1=self.val_r_seg1[:val_len].copy(),
            val_r_seg2=self.val_r_seg2[:val_len].copy(),
            val_index=np.int64(val_len),
            val_full=np.bool_(self.val_full),
            p_i=p_i,
            fold_i=fold_i,
        )

    def complete_episode_trajectories(self, max_episodes=20):
        """Last ``max_episodes`` finished episodes (skip in-progress tail)."""
        episodes_sa = []
        episodes_r = []
        for sa, r in zip(self.inputs, self.targets):
            if isinstance(sa, list):
                if len(sa) == 0:
                    continue
                sa = np.asarray(sa)
            if not isinstance(sa, np.ndarray) or sa.size == 0:
                continue
            episodes_sa.append(np.asarray(sa, dtype=np.float32))
            episodes_r.append(np.asarray(r, dtype=np.float32))
        if self.inputs:
            last = self.inputs[-1]
            if isinstance(last, np.ndarray) and last.size > 0 and episodes_sa:
                episodes_sa = episodes_sa[:-1]
                episodes_r = episodes_r[:-1]
        if len(episodes_sa) > max_episodes:
            episodes_sa = episodes_sa[-max_episodes:]
            episodes_r = episodes_r[-max_episodes:]
        return episodes_sa, episodes_r

    def dump_episode_archive_npz(self, path, step, max_episodes=20):
        episodes_sa, episodes_r = self.complete_episode_trajectories(max_episodes)
        if not episodes_sa:
            np.savez_compressed(
                path,
                step=np.int64(step),
                n_episodes=np.int64(0),
                episode_lengths=np.zeros((0,), dtype=np.int32),
                sa_flat=np.zeros((0, self.ds + self.da), dtype=np.float32),
                r_flat=np.zeros((0, 1), dtype=np.float32),
                episode_starts=np.zeros((0,), dtype=np.int64),
            )
            return
        lengths = np.array([e.shape[0] for e in episodes_sa], dtype=np.int32)
        sa_flat = np.concatenate(episodes_sa, axis=0)
        r_flat = np.concatenate(episodes_r, axis=0)
        starts = np.zeros(len(lengths), dtype=np.int64)
        if len(lengths) > 1:
            starts[1:] = np.cumsum(lengths[:-1])
        np.savez_compressed(
            path,
            step=np.int64(step),
            n_episodes=np.int64(len(episodes_sa)),
            episode_lengths=lengths,
            sa_flat=sa_flat,
            r_flat=r_flat,
            episode_starts=starts,
        )
    
    def get_train_acc(self):
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            return float('nan')
        return self.preference_accuracy(
            self.buffer_seg1[:max_len],
            self.buffer_seg2[:max_len],
            self.buffer_label[:max_len],
        )

    def get_heldout_acc(self):
        max_len = self.val_capacity if self.val_full else self.val_index
        if max_len == 0:
            return float('nan')
        return self.preference_accuracy(
            self.val_seg1[:max_len],
            self.val_seg2[:max_len],
            self.val_label[:max_len],
        )

    def get_fixed_ref_acc(self):
        if not self.fixed_ref_ready:
            return float('nan')
        return self.preference_accuracy(
            self.fixed_ref_seg1,
            self.fixed_ref_seg2,
            self.fixed_ref_label,
        )

    def preference_accuracy(self, sa_t_1, sa_t_2, labels):
        """Mean ensemble accuracy on hard 0/1 preference labels (skips equals=-1)."""
        labels = np.asarray(labels).reshape(-1)
        if labels.size == 0:
            return float('nan')
        valid = labels >= 0
        if not np.any(valid):
            return float('nan')
        sa_t_1 = sa_t_1[valid]
        sa_t_2 = sa_t_2[valid]
        labels_t = torch.from_numpy(labels[valid]).long().to(device)

        ensemble_acc = np.zeros(self.de, dtype=np.float64)
        with torch.no_grad():
            for member in range(self.de):
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
                _, predicted = torch.max(r_hat.data, 1)
                ensemble_acc[member] = (predicted == labels_t).float().mean().item()
        return float(np.mean(ensemble_acc))

    def get_oracle_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2):
        """Clean oracle labels for metrics (ignore training teacher noise/skip/equal/BT)."""
        saved = (
            self.teacher_beta,
            self.teacher_gamma,
            self.teacher_eps_mistake,
            self.teacher_eps_skip,
            self.teacher_eps_equal,
            self.teacher_thres_skip,
            self.teacher_thres_equal,
            self.teacher_mode,
            self.log_teacher_acc,
        )
        self.teacher_beta = -1
        self.teacher_gamma = 1
        self.teacher_eps_mistake = 0
        self.teacher_eps_skip = 0
        self.teacher_eps_equal = 0
        self.teacher_thres_skip = 0
        self.teacher_thres_equal = 0
        self.teacher_mode = 'default'
        self.log_teacher_acc = False
        try:
            return self.get_label(sa_t_1, sa_t_2, r_t_1, r_t_2, record_stats=False)
        finally:
            (
                self.teacher_beta,
                self.teacher_gamma,
                self.teacher_eps_mistake,
                self.teacher_eps_skip,
                self.teacher_eps_equal,
                self.teacher_thres_skip,
                self.teacher_thres_equal,
                self.teacher_mode,
                self.log_teacher_acc,
            ) = saved

    def set_fixed_reference(self, sa_t_1, sa_t_2, labels):
        self.fixed_ref_seg1 = np.asarray(sa_t_1, dtype=np.float32).copy()
        self.fixed_ref_seg2 = np.asarray(sa_t_2, dtype=np.float32).copy()
        self.fixed_ref_label = np.asarray(labels, dtype=np.float32).reshape(-1, 1).copy()
        self.fixed_ref_ready = True

    def maybe_init_fixed_reference(self):
        if self.fixed_ref_ready or self.fixed_ref_size <= 0:
            return False
        if len(self.inputs) < 2:
            return False
        # Need at least one completed trajectory of full length.
        if len(self.inputs[0]) == 0:
            return False
        sa_t_1, sa_t_2, r_t_1, r_t_2 = self.get_queries(mb_size=self.fixed_ref_size)
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_oracle_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        if labels is None or len(labels) == 0:
            return False
        self.set_fixed_reference(sa_t_1, sa_t_2, labels)
        return True
    
    def get_queries(self, mb_size=20):
        len_traj, max_len = len(self.inputs[0]), len(self.inputs)
        img_t_1, img_t_2 = None, None
        
        if len(self.inputs[-1]) < len_traj:
            max_len = max_len - 1
        
        # get train traj
        train_inputs = np.array(self.inputs[:max_len])
        train_targets = np.array(self.targets[:max_len])
   
        batch_index_2 = np.random.choice(max_len, size=mb_size, replace=True)
        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1
        
        batch_index_1 = np.random.choice(max_len, size=mb_size, replace=True)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
                
        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        # Generate time index 
        time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.size_segment)) for i in range(mb_size)])
        time_index_2 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        time_index_1 = time_index + np.random.choice(len_traj-self.size_segment, size=mb_size, replace=True).reshape(-1,1)
        
        sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
        r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
        sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
        r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
                
        return sa_t_1, sa_t_2, r_t_1, r_t_2

    def _write_circular(self, seg1_buf, seg2_buf, label_buf, index, full_flag_name,
                        sa_t_1, sa_t_2, labels, capacity,
                        r_seg1_buf=None, r_seg2_buf=None, r_seg1=None, r_seg2=None):
        total_sample = sa_t_1.shape[0]
        next_index = index + total_sample
        write_r = (
            r_seg1_buf is not None and r_seg2_buf is not None
            and r_seg1 is not None and r_seg2 is not None
        )
        if next_index >= capacity:
            setattr(self, full_flag_name, True)
            maximum_index = capacity - index
            np.copyto(seg1_buf[index:capacity], sa_t_1[:maximum_index])
            np.copyto(seg2_buf[index:capacity], sa_t_2[:maximum_index])
            np.copyto(label_buf[index:capacity], labels[:maximum_index])
            if write_r:
                np.copyto(r_seg1_buf[index:capacity], r_seg1[:maximum_index])
                np.copyto(r_seg2_buf[index:capacity], r_seg2[:maximum_index])
            remain = total_sample - maximum_index
            if remain > 0:
                np.copyto(seg1_buf[0:remain], sa_t_1[maximum_index:])
                np.copyto(seg2_buf[0:remain], sa_t_2[maximum_index:])
                np.copyto(label_buf[0:remain], labels[maximum_index:])
                if write_r:
                    np.copyto(r_seg1_buf[0:remain], r_seg1[maximum_index:])
                    np.copyto(r_seg2_buf[0:remain], r_seg2[maximum_index:])
            return remain
        np.copyto(seg1_buf[index:next_index], sa_t_1)
        np.copyto(seg2_buf[index:next_index], sa_t_2)
        np.copyto(label_buf[index:next_index], labels)
        if write_r:
            np.copyto(r_seg1_buf[index:next_index], r_seg1)
            np.copyto(r_seg2_buf[index:next_index], r_seg2)
        return next_index

    def put_queries(self, sa_t_1, sa_t_2, labels, r_seg1=None, r_seg2=None):
        """Store labeled pairs; optionally hold out a fraction never used for training."""
        labels = np.asarray(labels).reshape(-1, 1)
        total_sample = sa_t_1.shape[0]
        if total_sample == 0:
            return

        if r_seg1 is None:
            r_seg1 = np.full((total_sample, 1), np.nan, dtype=np.float32)
        else:
            r_seg1 = np.asarray(r_seg1, dtype=np.float32).reshape(-1, 1)
        if r_seg2 is None:
            r_seg2 = np.full((total_sample, 1), np.nan, dtype=np.float32)
        else:
            r_seg2 = np.asarray(r_seg2, dtype=np.float32).reshape(-1, 1)

        n_val = 0
        if self.val_fraction > 0 and total_sample > 1:
            n_val = int(total_sample * self.val_fraction)
            # Keep at least one train example so RM updates still have data.
            n_val = min(n_val, total_sample - 1)

        if n_val > 0:
            perm = np.random.permutation(total_sample)
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
            self.val_index = self._write_circular(
                self.val_seg1, self.val_seg2, self.val_label,
                self.val_index, 'val_full',
                sa_t_1[val_idx], sa_t_2[val_idx], labels[val_idx],
                self.val_capacity,
                r_seg1_buf=self.val_r_seg1, r_seg2_buf=self.val_r_seg2,
                r_seg1=r_seg1[val_idx], r_seg2=r_seg2[val_idx])
            sa_t_1 = sa_t_1[train_idx]
            sa_t_2 = sa_t_2[train_idx]
            labels = labels[train_idx]
            r_seg1 = r_seg1[train_idx]
            r_seg2 = r_seg2[train_idx]

        if sa_t_1.shape[0] == 0:
            return
        self.buffer_index = self._write_circular(
            self.buffer_seg1, self.buffer_seg2, self.buffer_label,
            self.buffer_index, 'buffer_full',
            sa_t_1, sa_t_2, labels,
            self.capacity,
            r_seg1_buf=self.buffer_r_seg1, r_seg2_buf=self.buffer_r_seg2,
            r_seg1=r_seg1, r_seg2=r_seg2)

    def _store_labeled_batch(self, sa_t_1, sa_t_2, r_t_1, r_t_2, labels):
        if labels is None or len(labels) == 0:
            return
        r_seg1 = np.sum(r_t_1, axis=1).reshape(-1, 1).astype(np.float32)
        r_seg2 = np.sum(r_t_2, axis=1).reshape(-1, 1).astype(np.float32)
        self.put_queries(sa_t_1, sa_t_2, labels, r_seg1=r_seg1, r_seg2=r_seg2)
            
    def get_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2, record_stats=True):
        sum_r_t_1 = np.sum(r_t_1, axis=1)
        sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # skip the query
        if self.teacher_thres_skip > 0: 
            max_r_t = np.maximum(sum_r_t_1, sum_r_t_2)
            max_index = (max_r_t > self.teacher_thres_skip).reshape(-1)
            if sum(max_index) == 0:
                return None, None, None, None, []

            sa_t_1 = sa_t_1[max_index]
            sa_t_2 = sa_t_2[max_index]
            r_t_1 = r_t_1[max_index]
            r_t_2 = r_t_2[max_index]
            sum_r_t_1 = np.sum(r_t_1, axis=1)
            sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # equally preferable (pre-gamma margin, matches prior B-Pref behavior)
        margin_index = (np.abs(sum_r_t_1 - sum_r_t_2) < self.teacher_thres_equal).reshape(-1)
        
        # perfectly rational
        seg_size = r_t_1.shape[1]
        temp_r_t_1 = r_t_1.copy()
        temp_r_t_2 = r_t_2.copy()
        for index in range(seg_size-1):
            temp_r_t_1[:,:index+1] *= self.teacher_gamma
            temp_r_t_2[:,:index+1] *= self.teacher_gamma
        sum_r_t_1 = np.sum(temp_r_t_1, axis=1)
        sum_r_t_2 = np.sum(temp_r_t_2, axis=1)

        # True ties under the labeling sums (and equal-threshold ties).
        exact_tie = (sum_r_t_1.reshape(-1) == sum_r_t_2.reshape(-1))
        tie_mask = np.asarray(margin_index).reshape(-1) | exact_tie
            
        rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
        mode = (self.teacher_mode or 'default').lower()
        n_flipped = 0
        self.last_teacher_beta_t = float('nan')

        if mode == 'bt_matched':
            delta = (sum_r_t_2 - sum_r_t_1).reshape(-1)
            nontie = ~tie_mask
            abs_m = np.abs(delta[nontie])
            beta_t = self.bisect_beta_for_target_acc(abs_m, self.target_acc)
            if beta_t != beta_t:  # NaN fallback
                beta_t = 1.0
            self.last_teacher_beta_t = float(beta_t)
            # P(label=1) = σ(β ΔR), ΔR = sum2 - sum1 (matches BT softmax[:, 1]).
            p_pref2 = self._sigmoid(beta_t * delta)
            labels = (np.random.rand(len(p_pref2)) < p_pref2).astype(np.int64).reshape(-1, 1)
        elif self.teacher_beta > 0:  # Bradley-Terry / fixed Stoc
            self.last_teacher_beta_t = float(self.teacher_beta)
            r_hat = torch.cat([torch.Tensor(sum_r_t_1), 
                               torch.Tensor(sum_r_t_2)], axis=-1)
            r_hat = r_hat*self.teacher_beta
            ent = F.softmax(r_hat, dim=-1)[:, 1]
            labels = torch.bernoulli(ent).int().numpy().reshape(-1, 1)
        else:
            labels = rational_labels.copy() if isinstance(rational_labels, np.ndarray) else np.asarray(rational_labels)
            if labels.ndim == 1:
                labels = labels.reshape(-1, 1)
        
        # making a mistake
        len_labels = labels.shape[0]
        rand_num = np.random.rand(len_labels)
        noise_index = rand_num <= self.teacher_eps_mistake
        n_flipped = int(np.sum(noise_index))
        labels = labels.copy()
        labels[noise_index] = 1 - labels[noise_index]
 
        # equally preferable
        labels[margin_index] = -1

        if record_stats:
            # For equal labels (-1), treat as ties for accuracy (already in margin_index).
            self._record_teacher_acc(labels, rational_labels.reshape(-1, 1), tie_mask, n_flipped)

        # Phase 2 arm C. The Mistake draw has already been consumed, and the
        # teacher-accuracy log still sees the flipped labels. Discard happens
        # before either preference buffer is written.
        if self.oracle_filter:
            keep = ~np.asarray(noise_index, dtype=bool).reshape(-1)
            sa_t_1 = sa_t_1[keep]
            sa_t_2 = sa_t_2[keep]
            r_t_1 = r_t_1[keep]
            r_t_2 = r_t_2[keep]
            labels = labels[keep]

        return sa_t_1, sa_t_2, r_t_1, r_t_2, labels
    
    def kcenter_sampling(self):
        
        # get queries
        num_init = self.mb_size*self.large_batch
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=num_init)
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init, -1),  
                                  temp_sa_t_2.reshape(num_init, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = KCenterGreedy(temp_sa, tot_sa, self.mb_size)

        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]
        
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def kcenter_disagree_sampling(self):
        
        num_init = self.mb_size*self.large_batch
        num_init_half = int(num_init*0.5)
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=num_init)
        
        # get final queries based on uncertainty
        _, disagree = self.get_rank_probability(sa_t_1, sa_t_2)
        top_k_index = (-disagree).argsort()[:num_init_half]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init_half, -1),  
                                  temp_sa_t_2.reshape(num_init_half, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = KCenterGreedy(temp_sa, tot_sa, self.mb_size)
        
        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]

        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def kcenter_entropy_sampling(self):
        
        num_init = self.mb_size*self.large_batch
        num_init_half = int(num_init*0.5)
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=num_init)
        
        
        # get final queries based on uncertainty
        entropy, _ = self.get_entropy(sa_t_1, sa_t_2)
        top_k_index = (-entropy).argsort()[:num_init_half]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init_half, -1),  
                                  temp_sa_t_2.reshape(num_init_half, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = KCenterGreedy(temp_sa, tot_sa, self.mb_size)
        
        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]

        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def uniform_sampling(self):
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=self.mb_size)
            
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def disagreement_sampling(self):
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=self.mb_size*self.large_batch)
        
        # get final queries based on uncertainty
        _, disagree = self.get_rank_probability(sa_t_1, sa_t_2)
        top_k_index = (-disagree).argsort()[:self.mb_size]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]        
        
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def entropy_sampling(self):
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries(
            mb_size=self.mb_size*self.large_batch)
        
        # get final queries based on uncertainty
        entropy, _ = self.get_entropy(sa_t_1, sa_t_2)
        
        top_k_index = (-entropy).argsort()[:self.mb_size]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(    
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self._store_labeled_batch(sa_t_1, sa_t_2, r_t_1, r_t_2, labels)
        
        return len(labels)
    
    def train_reward(self):
        if self.rime:
            return self._train_reward_rime()
        if self.mcp:
            return self._train_reward_mcp()
        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            return ensemble_acc.astype(np.float64)
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        
        num_epochs = int(np.ceil(max_len/self.train_batch_size))
        list_debug_loss1, list_debug_loss2 = [], []
        total = 0
        
        for epoch in range(num_epochs):
            self.opt.zero_grad()
            loss = 0.0
            
            last_index = (epoch+1)*self.train_batch_size
            if last_index > max_len:
                last_index = max_len
                
            for member in range(self.de):
                
                # get random batch
                idxs = total_batch_index[member][epoch*self.train_batch_size:last_index]
                sa_t_1 = self.buffer_seg1[idxs]
                sa_t_2 = self.buffer_seg2[idxs]
                labels = self.buffer_label[idxs]
                labels = torch.from_numpy(labels.flatten()).long().to(device)
                
                if member == 0:
                    total += labels.size(0)
                
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

                # compute loss
                curr_loss = self.CEloss(r_hat, labels)
                loss += curr_loss
                ensemble_losses[member].append(curr_loss.item())
                
                # compute acc
                _, predicted = torch.max(r_hat.data, 1)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct
                
            loss.backward()
            self.opt.step()
        
        ensemble_acc = ensemble_acc / total
        
        return ensemble_acc

    def _train_reward_mcp(self):
        """PEBBLE cross-entropy with MCP mixup on the same batch.

        Official ``train_reward_mixup`` (JongKook-Heo/MCP b1cd9c5) draws one
        Beta(α, α) weight, mixes both segments and the soft target, and by
        default concatenates the original batch with the mixed batch
        (``original_concat: true``). Accuracy is counted on the original
        rows only. ``r_seg`` is not read.
        """
        import nsd.mcp as mcp

        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            return ensemble_acc.astype(np.float64)
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        num_epochs = int(np.ceil(max_len / self.train_batch_size))
        total = 0
        for epoch in range(num_epochs):
            self.opt.zero_grad()
            loss = 0.0
            last_index = (epoch + 1) * self.train_batch_size
            if last_index > max_len:
                last_index = max_len
            for member in range(self.de):
                idxs = total_batch_index[member][epoch * self.train_batch_size:last_index]
                sa_t_1 = np.array(self.buffer_seg1[idxs], copy=True)
                sa_t_2 = np.array(self.buffer_seg2[idxs], copy=True)
                labels = self.buffer_label[idxs]
                labels = torch.from_numpy(labels.flatten()).long()
                if member == 0:
                    total += labels.size(0)
                uniform_index = labels == -1
                labels = labels.clone()
                labels[uniform_index] = 0
                target = torch.zeros((labels.size(0), 2))
                target.scatter_(1, labels.unsqueeze(1), self.label_target)
                target += self.label_margin
                if int(uniform_index.sum().item()) > 0:
                    target[uniform_index] = 0.5
                lam = float(np.random.beta(self.mcp_alpha, self.mcp_alpha))
                perm = torch.randperm(labels.size(0)).cpu().numpy()
                mixed_1, mixed_2, mixed_y = mcp.apply_mixup(
                    sa_t_1, sa_t_2, target.numpy(), lam, perm
                )
                # The official loop always forwards the concatenated batch.
                # original_concat selects whether the loss includes the original rows.
                in1 = np.concatenate([sa_t_1, mixed_1], axis=0)
                in2 = np.concatenate([sa_t_2, mixed_2], axis=0)
                soft = np.concatenate([target.numpy(), mixed_y], axis=0)
                r_hat1 = self.r_hat_member(in1, member=member)
                r_hat2 = self.r_hat_member(in2, member=member)
                r_hat = torch.cat([r_hat1.sum(axis=1), r_hat2.sum(axis=1)], axis=-1)
                soft_t = torch.from_numpy(np.ascontiguousarray(soft)).float().to(device)
                n_orig = labels.size(0)
                if self.mcp_original_concat:
                    curr_loss = self.softXEnt_loss(r_hat, soft_t)
                else:
                    curr_loss = self.softXEnt_loss(r_hat[n_orig:], soft_t[n_orig:])
                loss += curr_loss
                ensemble_losses[member].append(curr_loss.item())
                scored = r_hat[:n_orig]
                _, predicted = torch.max(scored.data, 1)
                correct = (predicted == labels.to(device)).sum().item()
                ensemble_acc[member] += correct
            loss.backward()
            self.opt.step()
        ensemble_acc = ensemble_acc / total
        return ensemble_acc
    
    def train_soft_reward(self):
        ensemble_losses = [[] for _ in range(self.de)]
        ensemble_acc = np.array([0 for _ in range(self.de)])
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            return ensemble_acc.astype(np.float64)
        total_batch_index = []
        for _ in range(self.de):
            total_batch_index.append(np.random.permutation(max_len))
        
        num_epochs = int(np.ceil(max_len/self.train_batch_size))
        list_debug_loss1, list_debug_loss2 = [], []
        total = 0
        
        for epoch in range(num_epochs):
            self.opt.zero_grad()
            loss = 0.0
            
            last_index = (epoch+1)*self.train_batch_size
            if last_index > max_len:
                last_index = max_len
                
            for member in range(self.de):
                
                # get random batch
                idxs = total_batch_index[member][epoch*self.train_batch_size:last_index]
                sa_t_1 = self.buffer_seg1[idxs]
                sa_t_2 = self.buffer_seg2[idxs]
                labels = self.buffer_label[idxs]
                labels = torch.from_numpy(labels.flatten()).long().to(device)
                
                if member == 0:
                    total += labels.size(0)
                
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

                # compute loss
                uniform_index = labels == -1
                labels[uniform_index] = 0
                target_onehot = torch.zeros_like(r_hat).scatter(1, labels.unsqueeze(1), self.label_target)
                target_onehot += self.label_margin
                if sum(uniform_index) > 0:
                    target_onehot[uniform_index] = 0.5
                curr_loss = self.softXEnt_loss(r_hat, target_onehot)
                loss += curr_loss
                ensemble_losses[member].append(curr_loss.item())
                
                # compute acc
                _, predicted = torch.max(r_hat.data, 1)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct
                
            loss.backward()
            self.opt.step()
        
        ensemble_acc = ensemble_acc / total
        
        return ensemble_acc

    def set_rime_lr_schedule(self, num_warmup_steps):
        """transformers 4.32.0 constant warmup. LambdaLR applies step 0 at init."""
        from torch.optim.lr_scheduler import LambdaLR
        from nsd.rime import warmup_multiplier

        warmup = int(num_warmup_steps)

        def _lr_lambda(current_step, warmup_steps=warmup):
            return warmup_multiplier(int(current_step), warmup_steps)

        self.rime_lr_schedule = LambdaLR(self.opt, _lr_lambda)

    def _train_reward_rime(self):
        """One reward-model update with the official selection rule.

        Flipped labels are restored before return. Precision and recall are
        stored on last_rime_log and are not used as an index.
        """
        import nsd.rime as rime

        ensemble_acc = np.zeros(self.de, dtype=np.float64)
        max_len = self.capacity if self.buffer_full else self.buffer_index
        if max_len == 0:
            self.last_rime_log = None
            return ensemble_acc

        p_hat_all = []
        with torch.no_grad():
            for member in range(self.de):
                r1 = self.r_hat_member(self.buffer_seg1[:max_len], member=member)
                r2 = self.r_hat_member(self.buffer_seg2[:max_len], member=member)
                r_hat = torch.cat([r1.sum(axis=1), r2.sum(axis=1)], dim=-1)
                p_hat_all.append(F.softmax(r_hat, dim=-1).detach().cpu())
        predict = torch.stack(p_hat_all).mean(0).numpy()
        labels_np = np.array(self.buffer_label[:max_len], copy=True).reshape(-1)
        target = rime.targets_from_labels(
            labels_np, self.label_margin, self.teacher_eps_equal
        )
        scores = rime.preference_cross_entropy(predict, target)
        beta = rime.beta_schedule(
            self.rime_update_step, self.rime_beta_init, self.rime_beta_min, self.rime_k
        )
        prob_std = 0.0
        if self.rime_threshold_variance.lower() == 'prob':
            prob_std = rime.buffer_prob_std(predict[:, 0])
        rho_used = float(self.rime_kl.max)
        var_used = float(self.rime_kl.var)
        tau_lower, _base, uncertainty = rime.lower_threshold(
            rho_used,
            self.rime_alpha,
            beta,
            var_used,
            variance_mode=self.rime_threshold_variance,
            prob_std=prob_std,
        )
        tau_upper = rime.upper_threshold(self.rime_flipping_tau)
        kept, flip, excluded, overlap, trust = rime.selection_masks(
            scores, tau_lower, tau_upper
        )
        precision, recall = rime.discriminator_precision_recall(
            labels_np,
            self.buffer_r_seg1[:max_len],
            self.buffer_r_seg2[:max_len],
            kept,
        )
        self.rime_kl.update(scores[trust])
        train_index, flip_index = rime.training_indices(trust, flip)
        self.last_rime_log = {
            'rime_update_step': int(self.rime_update_step),
            'n_kept': int(np.sum(kept)),
            'n_flipped': int(np.sum(flip)),
            'n_excluded': int(np.sum(excluded)),
            'n_overlap': int(np.sum(overlap)),
            'tau_lower': float(tau_lower),
            'tau_upper': float(tau_upper),
            'beta': float(beta),
            'rho_max': rho_used,
            'kl_var': var_used,
            'uncertainty': float(uncertainty),
            'precision': float(precision),
            'recall': float(recall),
        }

        saved_labels = np.array(self.buffer_label[:max_len], copy=True)
        if flip_index.size:
            self.buffer_label[flip_index, 0] = 1.0 - self.buffer_label[flip_index, 0]
        total = 0
        try:
            n_train = int(train_index.size)
            if n_train > 0:
                num_batches = int(np.ceil(n_train / self.train_batch_size))
                permutations = [
                    np.random.permutation(train_index) for _ in range(self.de)
                ]
                for epoch in range(num_batches):
                    self.opt.zero_grad()
                    loss = 0.0
                    last_index = (epoch + 1) * self.train_batch_size
                    if last_index > n_train:
                        last_index = n_train
                    for member in range(self.de):
                        idxs = permutations[member][
                            epoch * self.train_batch_size:last_index
                        ]
                        sa_t_1 = self.buffer_seg1[idxs]
                        sa_t_2 = self.buffer_seg2[idxs]
                        labels = torch.from_numpy(
                            self.buffer_label[idxs].flatten()
                        ).long().to(device)
                        if member == 0:
                            total += int(labels.size(0))
                        r1 = self.r_hat_member(sa_t_1, member=member)
                        r2 = self.r_hat_member(sa_t_2, member=member)
                        r_hat = torch.cat([r1.sum(axis=1), r2.sum(axis=1)], dim=-1)
                        soft = self.label_margin > 0 or self.teacher_eps_equal > 0
                        if soft:
                            uniform_index = labels == -1
                            labels = labels.clone()
                            labels[uniform_index] = 0
                            target_onehot = torch.zeros_like(r_hat).scatter(
                                1, labels.unsqueeze(1), self.label_target
                            )
                            target_onehot += self.label_margin
                            if int(uniform_index.sum().item()) > 0:
                                target_onehot[uniform_index] = 0.5
                            curr_loss = self.softXEnt_loss(r_hat, target_onehot)
                        else:
                            curr_loss = self.CEloss(r_hat, labels)
                        loss += curr_loss
                        _, predicted = torch.max(r_hat.data, 1)
                        ensemble_acc[member] += (predicted == labels).sum().item()
                    loss.backward()
                    self.opt.step()
        finally:
            self.buffer_label[:max_len] = saved_labels

        if self.rime_lr_schedule is not None:
            self.rime_lr_schedule.step()
        if total > 0:
            ensemble_acc = ensemble_acc / total
        self.rime_update_step += 1
        return ensemble_acc