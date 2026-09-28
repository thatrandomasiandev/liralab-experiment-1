# Build the paper skeleton (NeurIPS 2026 style).
# Requires: latexmk, pdflatex, bibtex; neurips_2026.sty in this directory.

MAIN = main
LATEXMK = latexmk
LATEXMKFLAGS = -pdf -interaction=nonstopmode -file-line-error

.PHONY: all clean view

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib neurips_2026.sty
	$(LATEXMK) $(LATEXMKFLAGS) $(MAIN).tex

view: $(MAIN).pdf
	open $(MAIN).pdf

clean:
	$(LATEXMK) -C $(MAIN).tex
	rm -f $(MAIN).bbl $(MAIN).nav $(MAIN).snm $(MAIN).vrb
