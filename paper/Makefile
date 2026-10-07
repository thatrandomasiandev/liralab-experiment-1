# Build the paper skeleton (NeurIPS 2026 style).
# Requires: latexmk, pdflatex, bibtex; neurips_2026.sty in this directory.

MAIN = main
LATEXMK = latexmk
LATEXMKFLAGS = -pdf -interaction=nonstopmode -file-line-error

.PHONY: all v2 clean view

all: $(MAIN).pdf

v2: main_v2.pdf

$(MAIN).pdf: $(MAIN).tex refs.bib neurips_2026.sty generated/numbers.tex
	$(LATEXMK) $(LATEXMKFLAGS) $(MAIN).tex

main_v2.pdf: main_v2.tex refs.bib neurips_2026.sty generated/numbers.tex
	$(LATEXMK) $(LATEXMKFLAGS) main_v2.tex

view: $(MAIN).pdf
	open $(MAIN).pdf

clean:
	$(LATEXMK) -C $(MAIN).tex
	rm -f $(MAIN).bbl $(MAIN).nav $(MAIN).snm $(MAIN).vrb
