#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import csv
import json
import math
import os
import subprocess
import sys
import time
import pickle as pkl
import tqdm

from logger import Logger
from replay_buffer import ReplayBuffer
from reward_model import RewardModel
from collections import deque

import utils
import hydra


def _configure_determinism(cfg):
    """O35: optional cudnn / algo determinism. Exp1 historically did not set these."""
    if not bool(getattr(cfg, "deterministic", False)):
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        # Older torch: warn_only unsupported
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as exc:  # noqa: BLE001
            print(f"[determinism] use_deterministic_algorithms failed: {exc}")


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read_shipped_commit(repo_root: str):
    """The archive root file, one line of forty lowercase hex digits."""
    path = os.path.join(repo_root, "SHIPPED_COMMIT")
    try:
        text = open(path, encoding="utf-8").read().strip()
    except OSError:
        return None
    if len(text) == 40 and all(c in "0123456789abcdef" for c in text):
        return text
    return None


def _resolve_git_hash(repo_root: str):
    """Prefer SHIPPED_COMMIT. Fall back to git rev-parse. Else null."""
    shipped = _read_shipped_commit(repo_root)
    if shipped is not None:
        return shipped
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def _write_versions_json(work_dir, cfg):
    """Record stack versions + git hash at run start (O35)."""
    info = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn": (
            torch.backends.cudnn.version()
            if torch.cuda.is_available() and torch.backends.cudnn.is_available()
            else None
        ),
        "deterministic_cfg": bool(getattr(cfg, "deterministic", False)),
        "cubLAS_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "seed": int(cfg.seed),
        "nuisance_obs": bool(getattr(cfg, "nuisance_obs", False)),
        "rm_init_bias": float(getattr(cfg, "rm_init_bias", 0.0)),
    }
    try:
        from nsd.versions import host_gpu_fields

        info.update(host_gpu_fields())
    except Exception as exc:  # noqa: BLE001 — never block training on versions
        print(f"[versions] host_gpu_fields failed: {exc}")
        info.setdefault("hostname", os.environ.get("NSD_HOSTNAME"))
        info.setdefault("gpu_name", os.environ.get("NSD_GPU_NAME"))
    try:
        import mujoco  # type: ignore

        info["mujoco"] = getattr(mujoco, "__version__", str(mujoco))
    except Exception:
        try:
            import mujoco_py  # type: ignore

            info["mujoco"] = f"mujoco_py:{getattr(mujoco_py, '__version__', 'unknown')}"
        except Exception:
            info["mujoco"] = None
    try:
        import dm_control  # type: ignore

        info["dm_control"] = getattr(dm_control, "__version__", "unknown")
    except Exception:
        info["dm_control"] = None
    info["git_hash"] = _resolve_git_hash(_repo_root())
    path = os.path.join(work_dir, "versions.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[versions] wrote {path}")


class Workspace(object):
    def __init__(self, cfg):
        # Before _write_versions_json, which imports nsd. An editable install
        # otherwise keeps the first nsd it sees, and flap would not be this tree.
        if bool(getattr(cfg, "flap", False)):
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)

        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')

        self.cfg = cfg
        self.logger = Logger(
            self.work_dir,
            save_tb=cfg.log_save_tb,
            log_frequency=cfg.log_frequency,
            agent=cfg.agent.name)

        _configure_determinism(cfg)
        utils.set_seed_everywhere(cfg.seed)
        _write_versions_json(self.work_dir, cfg)
        self.device = torch.device(cfg.device)
        self.log_success = False
        
        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
        else:
            self.env = utils.make_env(cfg)
        
        cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
        cfg.agent.params.action_dim = self.env.action_space.shape[0]
        cfg.agent.params.action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        self.agent = hydra.utils.instantiate(cfg.agent)

        self.replay_buffer = ReplayBuffer(
            self.env.observation_space.shape,
            self.env.action_space.shape,
            int(cfg.replay_buffer_capacity),
            self.device)
        if bool(getattr(cfg, "qpa", False)):
            self.replay_buffer.max_episode_len = int(self.env._max_episode_steps)
        
        # for logging
        self.total_feedback = 0
        self.labeled_feedback = 0
        self.step = 0

        # Causal / frozen-window bookkeeping
        self.enable_causal_metrics = bool(cfg.enable_causal_metrics)
        self.window_id = -1
        self.window_start_step = 0
        self.reward_update_count = 0
        self._init_causal_csvs()

        # Separate env for on-policy preference accuracy (do not disturb train env).
        self.metric_env = None
        if self.enable_causal_metrics and int(cfg.onpolicy_acc_pairs) > 0:
            if 'metaworld' in cfg.env:
                self.metric_env = utils.make_metaworld_env(cfg)
            else:
                self.metric_env = utils.make_env(cfg)

        self.rime = bool(getattr(cfg, "rime", False))
        self.flap = bool(getattr(cfg, "flap", False))
        self.qpa = bool(getattr(cfg, "qpa", False))
        self.rime_warmup_steps = 0
        self.rime_k = int(getattr(cfg, "rime_k", 60))
        if self.rime:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)
            from nsd.rime import K_METAWORLD, StateEntStats, num_warmup_steps

            if "metaworld" in cfg.env:
                self.rime_k = K_METAWORLD
            self.rime_warmup_steps = num_warmup_steps(
                cfg.max_feedback, cfg.reward_batch, cfg.rime_least_reward_update
            )
            self.agent.rime_intrinsic = True
            self.agent.rime_state = StateEntStats()
        if self.flap or self.qpa or bool(getattr(cfg, "enslcb", False)) or bool(getattr(cfg, "mcp", False)):
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)

        # instantiating the reward model
        self.reward_model = RewardModel(
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            ensemble_size=cfg.ensemble_size,
            size_segment=cfg.segment,
            activation=cfg.activation, 
            lr=cfg.reward_lr,
            mb_size=cfg.reward_batch, 
            large_batch=cfg.large_batch, 
            label_margin=cfg.label_margin, 
            teacher_beta=cfg.teacher_beta, 
            teacher_gamma=cfg.teacher_gamma, 
            teacher_eps_mistake=cfg.teacher_eps_mistake, 
            teacher_eps_skip=cfg.teacher_eps_skip, 
            teacher_eps_equal=cfg.teacher_eps_equal,
            val_fraction=cfg.val_fraction,
            fixed_ref_size=cfg.fixed_ref_size,
            rm_init_bias=float(getattr(cfg, "rm_init_bias", 0.0)),
            log_teacher_acc=bool(getattr(cfg, "log_teacher_acc", False)),
            teacher_mode=str(getattr(cfg, "teacher_mode", "default")),
            target_acc=float(getattr(cfg, "target_acc", 0.8)),
            rime=self.rime,
            rime_threshold_variance=str(getattr(cfg, "rime_threshold_variance", "kl")),
            rime_threshold_alpha=float(getattr(cfg, "rime_threshold_alpha", 0.5)),
            rime_threshold_beta_init=float(getattr(cfg, "rime_threshold_beta_init", 3.0)),
            rime_threshold_beta_min=float(getattr(cfg, "rime_threshold_beta_min", 1.0)),
            rime_k=self.rime_k,
            rime_flipping_tau=float(getattr(cfg, "rime_flipping_tau", 0.001)),
            oracle_filter=bool(getattr(cfg, "oracle_filter", False)),
            flap=bool(getattr(cfg, "flap", False)),
            flap_z=float(getattr(cfg, "flap_z", 1.64)),
            flap_folds=int(getattr(cfg, "flap_folds", 5)),
            flap_mode=str(getattr(cfg, "flap_mode", "full")),
            flap_damping_rule=str(getattr(cfg, "flap_damping_rule", "trace_frac")),
            flap_damping_frac=float(getattr(cfg, "flap_damping_frac", 1e-3)),
            flap_damping_floor=float(getattr(cfg, "flap_damping_floor", 1e-6)),
            flap_damping_value=float(getattr(cfg, "flap_damping_value", 1e-3)),
            flap_comparator=str(getattr(cfg, "flap_comparator", "none")),
            flap_seed=int(getattr(cfg, "flap_seed", 0)),
            flap_fold_steps=int(getattr(cfg, "flap_fold_steps", 200)),
            flap_fold_lr=float(cfg.reward_lr),
            flap_bound=str(getattr(cfg, "flap_bound", "bernstein_cs")),
            qpa=self.qpa,
            qpa_n=int(getattr(cfg, "qpa_n", 10)),
            enslcb=bool(getattr(cfg, "enslcb", False)),
            mcp=bool(getattr(cfg, "mcp", False)),
            mcp_alpha=float(getattr(cfg, "mcp_alpha", 8.0)),
            mcp_original_concat=bool(getattr(cfg, "mcp_original_concat", True)),
        )
        
    def _init_causal_csvs(self):
        self.window_csv_path = os.path.join(self.work_dir, 'causal_window.csv')
        self.reward_csv_path = os.path.join(self.work_dir, 'reward_update_metrics.csv')
        self.log_teacher_acc = bool(getattr(self.cfg, "log_teacher_acc", False))
        reward_fields = [
            'step', 'window_id', 'reward_update_count', 'total_feedback',
            'labeled_feedback', 'train_fit_acc',
            'acc_train', 'acc_heldout', 'acc_onpolicy', 'acc_fixed_ref',
        ]
        if self.log_teacher_acc:
            reward_fields.extend([
                'teacher_acc_batch', 'teacher_acc_cum', 'teacher_ties',
                'teacher_n_batch', 'teacher_n_flipped', 'teacher_beta_t',
            ])
        if not self.enable_causal_metrics and not self.log_teacher_acc:
            return
        if self.enable_causal_metrics:
            with open(self.window_csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'step', 'episode', 'window_id', 'step_in_window',
                    'proxy_return', 'true_return', 'total_feedback',
                ])
                writer.writeheader()
        with open(self.reward_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=reward_fields)
            writer.writeheader()
        self._reward_csv_fields = reward_fields

    def _append_csv(self, path, row):
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

    def evaluate(self):
        average_episode_reward = 0
        average_true_episode_reward = 0
        success_rate = 0
        
        for episode in range(self.cfg.num_eval_episodes):
            obs = self.env.reset()
            self.agent.reset()
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                next_obs, reward, done, extra = self.env.step(action)
                reward_hat = self.reward_model.r_hat(
                    np.concatenate([obs, action], axis=-1))

                episode_reward += reward_hat
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])
                obs = next_obs
                
            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success
            
        average_episode_reward /= self.cfg.num_eval_episodes
        average_true_episode_reward /= self.cfg.num_eval_episodes
        if self.log_success:
            success_rate /= self.cfg.num_eval_episodes
            success_rate *= 100.0
        
        self.logger.log('eval/episode_reward', average_episode_reward,
                        self.step)
        self.logger.log('eval/true_episode_reward', average_true_episode_reward,
                        self.step)
        if self.log_success:
            self.logger.log('eval/success_rate', success_rate,
                    self.step)
            self.logger.log('train/true_episode_success', success_rate,
                        self.step)
        self.logger.dump(self.step)

    def measure_onpolicy_acc(self):
        """Roll out current policy on metric_env; oracle-label; score frozen RM."""
        n_pairs = int(self.cfg.onpolicy_acc_pairs)
        n_episodes = int(self.cfg.onpolicy_acc_episodes)
        if n_pairs <= 0 or n_episodes <= 0 or self.metric_env is None:
            return float('nan')

        segment = int(self.cfg.segment)
        traj_sa = []
        traj_r = []
        for _ in range(n_episodes):
            obs = self.metric_env.reset()
            self.agent.reset()
            done = False
            episode_step = 0
            sa_steps = []
            r_steps = []
            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                next_obs, reward, done, _extra = self.metric_env.step(action)
                sa_steps.append(np.concatenate([obs, action], axis=-1))
                r_steps.append([reward])
                obs = next_obs
                episode_step += 1
                if episode_step >= self.metric_env._max_episode_steps:
                    break
            if len(sa_steps) >= segment:
                traj_sa.append(np.asarray(sa_steps, dtype=np.float32))
                traj_r.append(np.asarray(r_steps, dtype=np.float32))

        if len(traj_sa) < 2:
            return float('nan')

        # Match get_queries: require equal-length trajs; truncate to min length.
        min_len = min(len(t) for t in traj_sa)
        if min_len < segment:
            return float('nan')
        traj_sa = [t[:min_len] for t in traj_sa]
        traj_r = [t[:min_len] for t in traj_r]
        train_inputs = np.stack(traj_sa, axis=0)
        train_targets = np.stack(traj_r, axis=0)
        max_len = train_inputs.shape[0]

        batch_index_1 = np.random.choice(max_len, size=n_pairs, replace=True)
        batch_index_2 = np.random.choice(max_len, size=n_pairs, replace=True)
        sa_t_1 = train_inputs[batch_index_1]
        r_t_1 = train_targets[batch_index_1]
        sa_t_2 = train_inputs[batch_index_2]
        r_t_2 = train_targets[batch_index_2]

        time_index = np.array([
            list(range(i * min_len, i * min_len + segment)) for i in range(n_pairs)
        ])
        max_start = min_len - segment
        time_index_1 = time_index + np.random.choice(
            max_start + 1, size=n_pairs, replace=True).reshape(-1, 1)
        time_index_2 = time_index + np.random.choice(
            max_start + 1, size=n_pairs, replace=True).reshape(-1, 1)

        sa_flat_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1])
        r_flat_1 = r_t_1.reshape(-1, r_t_1.shape[-1])
        sa_flat_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1])
        r_flat_2 = r_t_2.reshape(-1, r_t_2.shape[-1])
        sa_t_1 = np.take(sa_flat_1, time_index_1, axis=0)
        r_t_1 = np.take(r_flat_1, time_index_1, axis=0)
        sa_t_2 = np.take(sa_flat_2, time_index_2, axis=0)
        r_t_2 = np.take(r_flat_2, time_index_2, axis=0)

        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.reward_model.get_oracle_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        if labels is None or len(labels) == 0:
            return float('nan')
        return self.reward_model.preference_accuracy(sa_t_1, sa_t_2, labels)

    def log_reward_update_metrics(self, train_fit_acc):
        """Accuracy suite + checkpoints immediately after each RM update."""
        self.reward_update_count += 1
        self.window_id += 1
        self.window_start_step = self.step

        teacher_stats = {}
        if getattr(self, 'log_teacher_acc', False):
            teacher_stats = self.reward_model.pop_teacher_acc_stats()

        if self.enable_causal_metrics or teacher_stats:
            if self.enable_causal_metrics:
                self.reward_model.maybe_init_fixed_reference()

                acc_train = self.reward_model.get_train_acc()
                acc_heldout = self.reward_model.get_heldout_acc()
                acc_onpolicy = self.measure_onpolicy_acc()
                acc_fixed_ref = self.reward_model.get_fixed_ref_acc()
            else:
                acc_train = acc_heldout = acc_onpolicy = acc_fixed_ref = float('nan')

            metrics = {
                'step': self.step,
                'window_id': self.window_id,
                'reward_update_count': self.reward_update_count,
                'total_feedback': self.total_feedback,
                'labeled_feedback': self.labeled_feedback,
                'train_fit_acc': float(np.mean(train_fit_acc)) if np.ndim(train_fit_acc) else float(train_fit_acc),
                'acc_train': acc_train,
                'acc_heldout': acc_heldout,
                'acc_onpolicy': acc_onpolicy,
                'acc_fixed_ref': acc_fixed_ref,
            }
            metrics.update(teacher_stats)
            # Keep CSV column order stable when header was pre-written.
            fields = getattr(self, '_reward_csv_fields', list(metrics.keys()))
            ordered = {k: metrics.get(k, float('nan')) for k in fields}
            with open(self.reward_csv_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writerow(ordered)

            if self.enable_causal_metrics:
                # Log into meters for TB/console on the next train dump; do not dump here
                # (avoids mid-episode train.csv rows and CSV schema races).
                for key, value in [
                    ('train/window_id', self.window_id),
                    ('train/reward_acc_train', acc_train),
                    ('train/reward_acc_heldout', acc_heldout),
                    ('train/reward_acc_onpolicy', acc_onpolicy),
                    ('train/reward_acc_fixed_ref', acc_fixed_ref),
                ]:
                    if value == value:  # skip NaN
                        self.logger.log(key, value, self.step, log_frequency=1)

                def _fmt(x):
                    return 'nan' if x != x else f'{x:.4f}'

                print(
                    f"[causal] RM update #{self.reward_update_count} step={self.step} "
                    f"window={self.window_id} "
                    f"acc_train={_fmt(acc_train)} acc_heldout={_fmt(acc_heldout)} "
                    f"acc_onpolicy={_fmt(acc_onpolicy)} acc_fixed_ref={_fmt(acc_fixed_ref)}"
                )
            if teacher_stats:
                def _fmt_t(x):
                    return 'nan' if x != x else f'{x:.4f}'
                print(
                    f"[teacher_acc] batch={_fmt_t(teacher_stats.get('teacher_acc_batch', float('nan')))} "
                    f"cum={_fmt_t(teacher_stats.get('teacher_acc_cum', float('nan')))} "
                    f"ties={teacher_stats.get('teacher_ties', 0)} "
                    f"beta_t={_fmt_t(teacher_stats.get('teacher_beta_t', float('nan')))}"
                )

        if self.cfg.save_rm_every_update:
            ckpt_dir = os.path.join(self.work_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            self.reward_model.save(ckpt_dir, self.step)
            self.agent.save(ckpt_dir, self.step)

        if getattr(self.cfg, 'dump_nullspace', False):
            ckpt_dir = os.path.join(self.work_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            pref_path = os.path.join(ckpt_dir, f'prefbuf_{self.step}.npz')
            self.reward_model.dump_preference_buffer_npz(pref_path, self.step)
    
    def _maybe_dump_episode_archive(self):
        if not getattr(self.cfg, 'dump_nullspace', False):
            return
        if self.step <= self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
            return
        ckpt_dir = os.path.join(self.work_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        arch_path = os.path.join(ckpt_dir, f'archive_{self.step}.npz')
        self.reward_model.dump_episode_archive_npz(arch_path, self.step)
    
    def learn_reward(self, first_flag=0):
                
        # get feedbacks
        labeled_queries, noisy_queries = 0, 0
        if first_flag == 1:
            # if it is first time to get feedback, need to use random sampling
            labeled_queries = self.reward_model.uniform_sampling()
        else:
            if self.cfg.feed_type == 0:
                labeled_queries = self.reward_model.uniform_sampling()
            elif self.cfg.feed_type == 1:
                labeled_queries = self.reward_model.disagreement_sampling()
            elif self.cfg.feed_type == 2:
                labeled_queries = self.reward_model.entropy_sampling()
            elif self.cfg.feed_type == 3:
                labeled_queries = self.reward_model.kcenter_sampling()
            elif self.cfg.feed_type == 4:
                labeled_queries = self.reward_model.kcenter_disagree_sampling()
            elif self.cfg.feed_type == 5:
                labeled_queries = self.reward_model.kcenter_entropy_sampling()
            else:
                raise NotImplementedError
        
        self.total_feedback += self.reward_model.mb_size
        self.labeled_feedback += labeled_queries
        
        train_acc = 0
        total_acc = 0
        if self.labeled_feedback > 0:
            # update reward
            completed_epoch = None
            for epoch in range(self.cfg.reward_update):
                if self.rime:
                    train_acc = self.reward_model.train_reward()
                    self._append_rime_update_row(epoch)
                elif self.cfg.label_margin > 0 or self.cfg.teacher_eps_equal > 0:
                    train_acc = self.reward_model.train_soft_reward()
                else:
                    train_acc = self.reward_model.train_reward()
                total_acc = np.mean(train_acc)
                completed_epoch = epoch

                if self.rime:
                    least = int(getattr(self.cfg, "rime_least_reward_update", 15))
                    if total_acc > 0.98 and epoch > least:
                        break
                elif total_acc > 0.97:
                    break
            # One rebuild after the last completed epoch, including an early stop.
            if self.flap and completed_epoch is not None:
                self.reward_model.refresh_flap(completed_epoch, self._flap_replay_rows())
                self._append_flap_update_row(completed_epoch)
                    
        print("Reward function is updated!! ACC: " + str(total_acc))
        self.log_reward_update_metrics(total_acc)

    def _append_rime_update_row(self, epoch):
        row = self.reward_model.last_rime_log
        if not row:
            return
        path = os.path.join(self.work_dir, "rime_update_metrics.csv")
        fields = [
            "step", "reward_epoch", "rime_update_step",
            "n_kept", "n_flipped", "n_excluded", "n_overlap",
            "tau_lower", "tau_upper", "beta", "rho_max", "kl_var", "uncertainty",
            "precision", "recall",
        ]
        out = {"step": self.step, "reward_epoch": int(epoch)}
        out.update(row)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow({key: out.get(key, "") for key in fields})
        print(
            f"[rime] step={self.step} epoch={epoch} "
            f"kept={row['n_kept']} flipped={row['n_flipped']} excluded={row['n_excluded']} "
            f"tau_lower={row['tau_lower']:.6f} tau_upper={row['tau_upper']:.6f} "
            f"precision={row['precision']} recall={row['recall']}"
        )

    def _flap_replay_rows(self):
        """Transitions currently in the replay buffer, as state-action rows."""
        buf = self.replay_buffer
        n = buf.capacity if buf.full else buf.idx
        if n <= 0:
            width = buf.obses.shape[-1] + buf.actions.shape[-1]
            return np.zeros((0, width), dtype=np.float64)
        return np.concatenate([buf.obses[:n], buf.actions[:n]], axis=-1)

    def _append_flap_update_row(self, epoch):
        row = self.reward_model.last_flap_log
        if not row:
            return
        path = os.path.join(self.work_dir, "flap_update_metrics.csv")
        fields = [
            "step", "reward_epoch", "eps_hat",
            "p_q10", "p_q50", "p_q90",
            "H_trace", "H_cond",
            "penalty_q10", "penalty_q50", "penalty_q90",
            "frac_penalty_gt_abs_r", "diag_rseg_agree", "rebuild_s",
        ]
        out = {"step": self.step, "reward_epoch": int(epoch)}
        out.update(row)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow({key: out.get(key, "") for key in fields})
        print(
            f"[flap] step={self.step} epoch={epoch} "
            f"eps={row['eps_hat']:.4f} "
            f"p50={row['p_q50']:.4f} "
            f"frac_penalty={row['frac_penalty_gt_abs_r']}"
        )

    def _rime_warm_start(self):
        """Five MSE steps per env step. train_RIME.py 320–336."""
        from agent.sac import compute_state_entropy
        from nsd.rime import WARM_START_STEPS, reward_model_warm_target

        stats = self.agent.rime_state
        dev = next(self.reward_model.ensemble[0].parameters()).device
        for _ in range(WARM_START_STEPS):
            unsup_obs, full_obs, unsup_act, _, _, _, _ = self.replay_buffer.sample_state_ent(
                self.agent.batch_size
            )
            state_entropy = compute_state_entropy(unsup_obs, full_obs, k=self.cfg.topK)
            target_np = reward_model_warm_target(
                state_entropy.detach().reshape(-1).cpu().numpy(),
                stats.mean,
                stats.std,
                stats.ent_min,
                stats.ent_max,
            )
            target = torch.as_tensor(target_np, dtype=torch.float32, device=dev).reshape(-1, 1)
            sa = torch.cat([unsup_obs, unsup_act], dim=-1).to(dev)
            self.reward_model.opt.zero_grad()
            loss = 0.0
            for member in range(self.reward_model.de):
                rew_hat = self.reward_model.ensemble[member](sa)
                loss = loss + F.mse_loss(rew_hat, target)
            loss.backward()
            self.reward_model.opt.step()

    def run(self):
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0
        
        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10) 
        start_time = time.time()

        interact_count = 0
        while self.step < self.cfg.num_train_steps:
            if done:
                if self.step > 0:
                    self.logger.log('train/duration', time.time() - start_time, self.step)
                    start_time = time.time()
                    self.logger.dump(
                        self.step, save=(self.step > self.cfg.num_seed_steps))

                # evaluate agent periodically
                if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                    self.logger.log('eval/episode', episode, self.step)
                    self.evaluate()
                
                self.logger.log('train/episode_reward', episode_reward, self.step)
                self.logger.log('train/true_episode_reward', true_episode_reward, self.step)
                self.logger.log('train/total_feedback', self.total_feedback, self.step)
                self.logger.log('train/labeled_feedback', self.labeled_feedback, self.step)
                if self.enable_causal_metrics:
                    step_in_window = self.step - self.window_start_step
                    self.logger.log('train/window_id', self.window_id, self.step)
                    self.logger.log('train/step_in_window', step_in_window, self.step)
                    self._append_csv(self.window_csv_path, {
                        'step': self.step,
                        'episode': episode,
                        'window_id': self.window_id,
                        'step_in_window': step_in_window,
                        'proxy_return': episode_reward,
                        'true_return': true_episode_reward,
                        'total_feedback': self.total_feedback,
                    })
                
                if self.log_success:
                    self.logger.log('train/episode_success', episode_success,
                        self.step)
                    self.logger.log('train/true_episode_success', episode_success,
                        self.step)
                
                obs = self.env.reset()
                self.agent.reset()
                done = False
                episode_reward = 0
                avg_train_true_return.append(true_episode_reward)
                true_episode_reward = 0
                if self.log_success:
                    episode_success = 0
                episode_step = 0
                episode += 1

                self.logger.log('train/episode', episode, self.step)
                        
            # sample action for data collection
            if self.step < self.cfg.num_seed_steps:
                action = self.env.action_space.sample()
            else:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            # run training update                
            if self.step == (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
                # update schedule
                if self.cfg.reward_schedule == 1:
                    frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                    if frac == 0:
                        frac = 0.01
                elif self.cfg.reward_schedule == 2:
                    frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                else:
                    frac = 1
                self.reward_model.change_batch(frac)
                
                # update margin --> not necessary / will be updated soon
                new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                self.reward_model.set_teacher_thres_skip(new_margin)
                self.reward_model.set_teacher_thres_equal(new_margin)
                
                if self.rime:
                    # train_RIME.py 264–278: relabel the warm-started model, then
                    # preferences, and do not reset the critic.
                    self.replay_buffer.relabel_with_predictor(self.reward_model)
                    self.reward_model.set_rime_lr_schedule(self.rime_warmup_steps)
                    self.learn_reward(first_flag=1)
                    self.replay_buffer.relabel_with_predictor(self.reward_model)
                    self.agent.update_after_reset(
                        self.replay_buffer, self.logger, self.step,
                        gradient_update=self.cfg.reset_update,
                        policy_update=True)
                else:
                    # first learn reward
                    self.learn_reward(first_flag=1)

                    # relabel buffer
                    self.replay_buffer.relabel_with_predictor(self.reward_model)

                    # reset Q due to unsuperivsed exploration
                    self.agent.reset_critic()

                    # update agent
                    self.agent.update_after_reset(
                        self.replay_buffer, self.logger, self.step,
                        gradient_update=self.cfg.reset_update,
                        policy_update=True)
                
                # reset interact_count
                interact_count = 0
            elif self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                # update reward function
                if self.total_feedback < self.cfg.max_feedback:
                    if interact_count == self.cfg.num_interact:
                        # update schedule
                        if self.cfg.reward_schedule == 1:
                            frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                            if frac == 0:
                                frac = 0.01
                        elif self.cfg.reward_schedule == 2:
                            frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                        else:
                            frac = 1
                        self.reward_model.change_batch(frac)
                        
                        # update margin --> not necessary / will be updated soon
                        new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                        self.reward_model.set_teacher_thres_skip(new_margin * self.cfg.teacher_eps_skip)
                        self.reward_model.set_teacher_thres_equal(new_margin * self.cfg.teacher_eps_equal)
                        
                        # corner case: new total feed > max feed
                        if self.reward_model.mb_size + self.total_feedback > self.cfg.max_feedback:
                            self.reward_model.set_batch(self.cfg.max_feedback - self.total_feedback)
                            
                        self.learn_reward()
                        self.replay_buffer.relabel_with_predictor(self.reward_model)
                        interact_count = 0
                        
                if self.qpa and self.total_feedback < self.cfg.max_feedback:
                    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    if root not in sys.path:
                        sys.path.insert(0, root)
                    from nsd.qpa import hybrid_batch_sizes
                    n_replay, n_aligned = hybrid_batch_sizes(
                        self.agent.batch_size, float(self.cfg.qpa_omega)
                    )
                    n_eps = min(
                        int(self.cfg.qpa_n),
                        max(0, len(self.reward_model.inputs) - 1),
                    )
                    if n_eps > 0 and n_replay > 0 and n_aligned > 0:
                        self.agent.update_qpa(
                            self.replay_buffer, self.logger, self.step,
                            n_replay, n_aligned, n_eps, 1,
                        )
                    else:
                        self.agent.update(self.replay_buffer, self.logger, self.step, 1)
                else:
                    self.agent.update(self.replay_buffer, self.logger, self.step, 1)
                
            # unsupervised exploration
            elif self.step > self.cfg.num_seed_steps:
                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step, 
                                            gradient_update=1, K=self.cfg.topK)
                if self.rime:
                    self._rime_warm_start()
                
            next_obs, reward, done, extra = self.env.step(action)
            reward_hat = self.reward_model.r_hat(np.concatenate([obs, action], axis=-1))

            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            episode_reward += reward_hat
            true_episode_reward += reward
            
            if self.log_success:
                episode_success = max(episode_success, extra['success'])
                
            # adding data to the reward training data
            self.reward_model.add_data(obs, action, reward, done)
            self.replay_buffer.add(
                obs, action, reward_hat, 
                next_obs, done, done_no_max)

            obs = next_obs
            episode_step += 1
            self.step += 1
            interact_count += 1

            if (
                self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps
                and interact_count % int(self.cfg.num_interact) == 0
            ):
                self._maybe_dump_episode_archive()
            
        self.agent.save(self.work_dir, self.step)
        self.reward_model.save(self.work_dir, self.step)
        
@hydra.main(config_path='config/train_PEBBLE.yaml', strict=True)
def main(cfg):
    workspace = Workspace(cfg)
    workspace.run()

if __name__ == '__main__':
    main()
