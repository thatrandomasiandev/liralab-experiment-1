.PHONY: check results paper

check:
	@python3 -m pytest -q
	@python3 tools/check_seeds.py
	@python3 tools/check_prereg.py
	@python3 tools/export_macros.py --lint
	@echo "CHECK OK"

results:
	python3 tools/export_macros.py --export

paper:
	cd paper && latexmk -pdf main.tex

paper-v2:
	python3 tools/export_macros.py --export
	cd paper && latexmk -pdf -interaction=nonstopmode -file-line-error main_v2.tex
