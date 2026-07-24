# Paper Folder — WinDOM (ICML 2026 Submission)

**Title:** *WinDOM: Self-Family Distillation for Small-Model GUI Grounding*
(arXiv: [2606.25964](https://arxiv.org/abs/2606.25964))

`windom_paper.pdf` is the final camera-ready build of `main.tex`.

## Folder structure

```
paper/
├── main.tex              ← paper source (8 pages, two-column)
├── main.bib              ← bibliography
├── windom_paper.pdf      ← compiled camera-ready PDF
├── icml2026.sty          ← official ICML 2026 style
├── icml2026.bst          ← official ICML 2026 BibTeX style
├── algorithm.sty         ← algorithm typesetting
├── algorithmic.sty       ← algorithmic environment
├── fancyhdr.sty          ← header/footer
├── figures/
│   ├── make_figures.py   ← regenerates the figure PDFs from eval_results/
│   ├── assets/           ← screenshots used by the TikZ figures in main.tex
│   └── fig*.pdf          ← shipped figure PDFs (see note below)
├── EVAL_PROTOCOL.md      ← evaluation protocol write-up
└── README.md             ← this file
```

> **Note on `make_figures.py`:** this is the final ("v4") figure-generation
> script — the one that produced the shipped, paper-used PDFs
> `fig1_pareto.pdf`, `fig3_overlay.pdf`, and `fig4_sft_trap.pdf`
> (verified via PDF creation metadata). Earlier design iterations
> (`make_figures_v2/v3.py`, the original 4-figure `make_figures.py`,
> `make_examples_fig.py`, `render_bbox_overlays.py`) were removed; their
> historical outputs (`fig2_pipeline.pdf`, `fig3_trajectory.pdf`,
> `fig_examples.pdf`, `fig_pareto.pdf`, `fig_sft_trap.pdf`, `fig_grpo_init.pdf`,
> `fig_overview.pdf`) are kept for reference but are **not** referenced by
> `main.tex` and cannot be regenerated with the kept script.

## Building the paper

```bash
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## Regenerating figures

```bash
cd paper/figures
python3 make_figures.py
```

Reads result JSONLs from `eval_results/` at the repository root (produced by
the wrappers in `launchers/`).

## Three contributions

1. **Browser-DOM-as-Label dataset pipeline** — `gui-dataset-win11react-v42-500`
2. **Self-EMA cold-start for GRPO** — label-free, teacherless warm-up
3. **Cold-start depth as first-class GRPO hyperparameter** — first systematic GUI study

## Champion numbers

| Metric | Model | CP | Score |
|---|---|---|---|
| Own-Test | grpo-sftcp900 | cp300 | **82.7%** |
| ScreenSpot-Pro | grpo4bh | cp300 | **55.9%** |
| OSWorld-G | grpo4bh | cp400 | **54.5%** |
| ScreenSpot-V2 | grpo4bh | cp400 | **88.8%** |
| Qwen3.5-VL-2B base | – | – | 83.0% (SS-v2) |
