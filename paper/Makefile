.PHONY: all en ja clean

all: en ja

en:
	tectonic main.tex

ja:
	tectonic main_ja.tex

# Fallback targets for traditional TeXLive installations
en-pdflatex:
	pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

ja-lualatex:
	lualatex main_ja.tex && bibtex main_ja && lualatex main_ja.tex && lualatex main_ja.tex

clean:
	rm -f main.pdf main_ja.pdf *.aux *.bbl *.blg *.log *.out *.toc
