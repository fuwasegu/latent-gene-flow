# Manuscript Sources (`paper/`)

This directory contains the self-contained arXiv LaTeX sources for the full 96-run study:

- `main.tex` — English arXiv manuscript (`cs.NE` / `cs.AI` / `cs.CV`, 7 figures, 19 verified citations)
- `main_ja.tex` — Japanese edition (dual-engine via `iftex`: `xeCJK` under `tectonic`/`xelatex`, `luatexja` under `lualatex`)
- `references.bib` — Shared BibTeX bibliography (19 entries)
- `figures/` — Vector PDF figures (`fig0`–`fig6`)
- `paper.tex` — Historical 3-page informal Japanese pilot write-up ("なんちゃって論文シリーズ No. 1", `n=1`, superseded by `main.tex`)

## Building PDFs Locally

### Recommended: `tectonic` (macOS / Linux, zero-config TeXLive bundle)

```bash
brew install tectonic   # macOS
cd paper
make                    # builds both main.pdf (EN) and main_ja.pdf (JA)
```

Or individually:

```bash
cd paper
tectonic main.tex       # -> main.pdf (14 pages)
tectonic main_ja.tex    # -> main_ja.pdf (13 pages; uses Hiragino ProN on macOS, Noto CJK JP on Linux)
```

### Traditional TeXLive (`pdflatex` / `lualatex`)

```bash
cd paper
make en-pdflatex        # pdflatex + bibtex (matches arXiv submission pipeline)
make ja-lualatex        # lualatex + bibtex (requires luatexja + Noto Serif/Sans CJK JP)
```
