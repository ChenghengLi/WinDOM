# WinDOM — Technical Report (paper ↔ code mapping)

This report maps every component of the paper
*"WinDOM: Self-Family Distillation for Small-Model GUI Grounding"*
(arXiv: [2606.25964](https://arxiv.org/abs/2606.25964)) to the code in this
repository, documents the exact recipes encoded in the launchers, and lists
what is missing and why.

---

## (a) Overview of contributions

1. **WinDOM corpus** — 54,425 GUI grounding records (screenshot, DOM-derived
   bounding box, natural-language instruction) harvested from
   [win11react](https://github.com/blueedgetechno/win11React), an open-source
   Windows 11 web reimplementation, driven headlessly with Playwright.
   Documentation: `data/README.md`, `data/stats.json`.
2. **Self-Family Distillation (SFD)** — rejection-sampling SFT of a
   Qwen3.5-2B student from a *same-family* teacher: either a frozen Qwen3.5-4B
   prompted with a noisy GT-bbox hint (`src/windom/training/sfd_4b.py`) or an EMA copy of
   the student itself (`src/windom/training/sfd_self_ema.py`). Reverse-KL on kept samples.
3. **Cold-start saturation depth as a first-class GRPO hyperparameter** —
   GRPO (`src/windom/training/grpo.py`) initialized from an under-saturated SFD/SFT
   checkpoint (step 100) beats initialization from the converged checkpoint
   (step 900). First systematic study of this effect for GUI grounding.

## (b) WinDOM corpus construction

The corpus is documented in `data/README.md` (format, provenance flags, known
limitations) and was built in **6 stages**:

1. **Scene capture (Playwright)** — open N apps in a layout, screenshot each
   intermediate state. 500 scenes, 6 layouts, 4 viewports, 15 apps → 2,013
   unique screenshots.
2. **DOM bbox scan** — extract every visible interactable element with its
   bounding box, with per-app occlusion checks (`13_full_dom_scan.py`).
3. **Pixel filters** — drop elements < 14×14 px, blank crops, oversized
   container regions.
4. **VLM labeling** (Gemini 2.5 Flash) — marked screenshot + DOM hint →
   4–14-word ScreenSpot-Pro-style instruction.
5. **VLM QA pass** (Gemini 2.5 Flash) — re-verifies each label; edits or drops
   mismatches. A further Claude-vision agent QA pass produced the
   `_agent_qa_edited` records, and `_relabel_dropped_v2.py` recovered records
   dropped by VLM API errors.
6. **Rule-based cleanup** — drops named-app-on-taskbar labels, wrong-size
   window-control bboxes, quoted-text-vs-DOM mismatches.

Audited label accuracy: ~75% (100-sample human audit; see `data/README.md`
§Known limitations).

> **Missing pieces (must be recovered from the training cluster).** The final
> harvester scripts were **never committed** to the source repository and are
> therefore **not in this repo**:
> - `16_collect_dataset.py` (the 6-stage orchestrator)
> - `13_full_dom_scan.py` (DOM bbox extraction)
> - `_relabel_dropped_v2.py` (Gemini relabeling of dropped records)
> - the Claude-vision QA-pass script
>
> What *is* included is the **predecessor pipeline** the harvester grew out of:
> the `src/webos_scrapper/` package (stages: crawl → annotate → deduplicate →
> explore → trajectory, see `src/webos_scrapper/pipeline.py`), the runners
> `runners/run_win11_scrapper.py` (executes the 500 Playwright CSS-selector
> trajectories in `trajectories/win11_css_500.jsonl` against win11react) and
> `runners/launch_parallel.py`, the configs in `configs/`, and the
> config-driven entry point `run_from_config.py`, and the pipeline config
> `configs/config_win11react.yml`.
> These document the crawling/annotation machinery; they do **not** by
> themselves regenerate the v4.2-500 corpus.

The corpus itself is **not** stored in this repo (screenshots are ~3.8 GB).
Fetch it from HuggingFace:

```bash
python3 scripts/download_dataset.py
# Chengheng/gui-dataset-win11react-v42-500  → data/win11react_v42_500/
# Chengheng/webos-grounding-clean-v2        → data/win11react_v42_500/clean_v2/
```

The training scripts consume `data/win11react_v42_500/gemma4_ready/{train,val,test}.jsonl`
(records: `messages`, `images`, `bbox` as `[y1,x1,y2,x2]` normalized 0-1000,
`task_type`). Despite the historical directory name, this is the Qwen-format
training split used by all v4.2 runs.

## (c) Self-Family Distillation (SFD)

Both SFD variants implement the same rejection-sampling loop; they differ only
in what the teacher is.

**Rejection-sampling loop** (per micro-batch, `train_step` in
`src/windom/training/sfd_4b.py:444` and `src/windom/training/sfd_self_ema.py:448`):

1. Build teacher messages from the student prompt plus privileged information
   — `build_teacher_messages` (`src/windom/training/sfd_4b.py:159`,
   `src/windom/training/sfd_self_ema.py:127`). In `--teacher-mode hint` the teacher sees
   the GT bbox with **±30 px jitter** (in 0-1000 normalized space) appended to
   the user turn as `Hint: the target is approximately within [xmin, ymin,
   xmax, ymax]`, plus the suffix `Now answer with the tool call only:`.
2. Teacher generates a click (≤ 40 new tokens,
   `--on-policy-max-new-tokens 40`).
3. Parse the prediction (`parse_tool_call`, `windom.core`) and **reject** the
   sample if the predicted point falls outside the GT bbox
   (`point_in_bbox`). Only kept samples produce a gradient.
4. Student update: **reverse KL** between student and teacher output
   distributions on the kept sample (`reverse_kl`, `src/windom/training/sfd_4b.py:427`;
   `--kl-type reverse --kl-temperature 1.0`). JSD is available as an
   alternative (`--kl-type jsd`).

**Teacher variants:**

- **SFD-4B** (`src/windom/training/sfd_4b.py`): frozen Qwen3.5-4B, same model family as
  the 2B student, loaded once and never updated. Launcher:
  `launchers/run_train_v42_4b_hint.sh`.
- **Self-EMA** (`src/windom/training/sfd_self_ema.py`): the teacher is an exponential
  moving average of the student weights, refreshed every step by
  `ema_update_teacher(student, teacher, alpha=0.01)`
  (`src/windom/training/sfd_self_ema.py:104`; `--ema-alpha 0.01`). Launchers:
  `run_train_v42_self_ema.sh` (2B), `run_train_v42_self_ema_4b.sh` (4B
  student=teacher arm). The v2 script additionally implements
  **best-of-N** teacher sampling (`_pick_best_per_row`,
  `src/windom/training/sfd_self_ema.py:572`; `train_step_v2`,
  `src/windom/training/sfd_self_ema.py:593`), a zoom-teacher mode, a **KTO** loss option
  (`kto_loss`, `src/windom/training/sfd_self_ema.py:424`), and **WiSE-FT** weight
  interpolation — these were exploration options, not used for the paper's
  headline numbers.

Common hyperparameters (all launchers): 1 epoch over the 54K corpus,
`batch_size 2` (1 for the 4B arm), `grad_accum 16`, `lr 5e-6`,
`--official-prompt` (exact ScreenSpot-Pro evaluator prompt, see
`OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE` in `windom.core.prompts`),
`--save-steps 100` — which is what makes the cp100/cp200/…/cp900 init grid
for GRPO available.

## (d) GRPO on top of the cold-start

`src/windom/training/grpo.py` uses TRL's `GRPOTrainer` with:

- **Reward** (`reward_accuracy`, `src/windom/training/grpo.py:113`): **GUI-G2
  Gaussian point reward** — `exp(-½[(Δx/σx)² + (Δy/σy)²])` between predicted
  and GT click, with σ scaled to the GT bbox dimensions. Unlike binary
  rewards, this keeps reward variance even when all generations land inside
  the bbox (avoids the `reward_std=0` dead-gradient problem). Plus a **0.1
  format bonus** (`reward_format`, `src/windom/training/grpo.py:147`) when the
  output parses as a valid tool call.
- **Hyperparameters** (all GRPO launchers): `num_generations=8`, `lr 2e-6`,
  `beta 0.0` (no KL regularizer), `loss_type="dapo"`,
  `scale_rewards="group"`, `temperature 1.3`, `epsilon 0.2`,
  `max_completion_length 64`, `batch-size 1`, `grad-accum 4`, 8000 prompts
  (`--n 8000`), save every 50 steps. Generation always passes
  `enable_thinking=False`, matching eval.

**Saturation-depth ablation** — the paper's key RL finding. Each arm is one
launcher; the only difference is `--model`/`--subfolder` (the cold-start
checkpoint):

| Init checkpoint | Launcher |
|---|---|
| SFT cp100 (under-saturated) | `launchers/run_train_v42_grpo.sh` |
| SFT cp900 (converged) | `launchers/run_train_v42_grpo_sft_cp900.sh` |
| SFD-4B cp100 (**champion**) | `launchers/run_train_v42_grpo_4bh.sh` |
| SFD-4B cp900 | `launchers/run_train_v42_grpo_4bhint_cp900.sh` |
| Self-EMA cp100 | `launchers/run_train_v42_grpo_ema_cp100.sh` |
| Self-EMA cp900 | `launchers/run_train_v42_grpo_ema_cp900.sh` |
| Self-EMA-4B cp100 | `launchers/run_train_v42_grpo_emacp100_4b.sh` |
| SFD-4B cp100, seed 123 / 2024 (error bars) | `run_train_v42_grpo_4bh_seed123.sh`, `run_train_v42_grpo_4bh_seed2024.sh` |

## (e) Evaluation protocol

Full protocol write-up: `paper/EVAL_PROTOCOL.md`. All evals: **greedy
decoding**, `enable_thinking=False`, metric = **point-in-bbox click accuracy**
(`point_in_bbox`, `windom.core`), predictions parsed with `parse_tool_call`.

| Benchmark | Script | Notes |
|---|---|---|
| WinDOM held-out test | `src/windom/evaluation/own_test.py` | `data/win11react_v42_500/gemma4_ready/test.jsonl`, `--official-prompt`, 2000 samples in the paper runs |
| ScreenSpot-Pro | `src/windom/evaluation/screenspot.py` | `--samples-json eval_benchmarks/screenspot_pro/samples.json` |
| ScreenSpot-V2 | `src/windom/evaluation/screenspot.py` | same script, `--samples-json eval_benchmarks/screenspot_v2/samples.json` |
| OSWorld-G | `src/windom/evaluation/osworld_g.py` | streams `MMInstruction/OSWorld-G` from HF; polygon GT handled by ray-casting |

`src/windom/evaluation/test_official_prompt.py` is a no-GPU sanity suite (prompt
template substitution, target-string building, hint injection with ±30 jitter,
parser round-trips, point-in-bbox accept/reject) — run it before launching
jobs. The three wrappers in `launchers/` (`template_eval_*.sh`) are the canonical
invocations; copy them and set `CHECKPOINT`/`SUBFOLDER`/`TAG`.

Note the shared library lives exactly once in `src/windom/core/`
(split by responsibility: `prompts.py`, `parsing.py`, `scoring.py`, `data.py`,
`misc.py`); every training/eval module imports it with plain
`from windom.core import ...`. The unified entry point is the Facade CLI
`python -m windom <command>` (`src/windom/cli.py`), which dispatches to the
module mains with lazy imports so `--help` works without torch installed.

## (f) Results (paper abstract)

- **SFD-4B + early-init (cp100) GRPO** vs base Qwen3.5-2B: **+5.4 OOD-mean**,
  +3.5 ScreenSpot-Pro, +7.0 OSWorld-G, +5.8 ScreenSpot-V2.
- **Self-EMA** cold-start nearly matches the frozen 4B teacher:
  **65.2 vs 66.3 OOD-mean** — i.e. the teacherless variant gives up only
  ~1 point while requiring no external model at all.
- Under-saturated GRPO init (cp100) consistently beats converged init
  (cp900) across SFT, SFD-4B, and self-EMA cold-starts.

Exact per-checkpoint numbers are reproducible with the eval templates above
against the public HF checkpoints (`Chengheng/webos-v42-*`).

## (g) Reproduction checklist

| Paper artifact | How to reproduce |
|---|---|
| WinDOM corpus (Table: dataset stats) | `scripts/download_dataset.py`; stats in `data/stats.json`; construction documented in `data/README.md` (final harvester scripts missing — §(b)) |
| SFT baseline rows | `launchers/run_train_v42_sft.sh` → eval templates |
| SFD-4B rows | `launchers/run_train_v42_4b_hint.sh` → eval templates |
| Self-EMA rows | `launchers/run_train_v42_self_ema.sh` (+ `_4b` arm) → eval templates |
| GRPO main results | `launchers/run_train_v42_grpo_4bh.sh` → `launchers/template_eval_*.sh` |
| Saturation-depth ablation (GRPO-init figure/table) | the 7 GRPO launchers in §(d) — cp100 vs cp900 for each cold-start |
| Seed error bars | `run_train_v42_grpo_4bh_seed{123,2024}.sh` vs `run_train_v42_grpo_4bh.sh` |
| ScreenSpot-Pro / SS-V2 / OSWorld-G / own-test numbers | `launchers/template_eval_{screenspot,osworld_g,own_test}.sh` against `Chengheng/webos-v42-*` checkpoints |
| Paper figures | `cd paper/figures && python3 make_figures.py` (the final "v4" script — regenerates the figure PDFs used by `main.tex`; reads result JSONLs from `eval_results/` at the repo root) |
| Paper PDF | `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` |
| Prompt/pipeline sanity | `PYTHONPATH=src python3 src/windom/evaluation/test_official_prompt.py` |

## (h) Known gaps and caveats

- **Final harvester scripts missing** (`16_collect_dataset.py`,
  `13_full_dom_scan.py`, `_relabel_dropped_v2.py`, Claude-vision QA pass) —
  never committed; recover from the cluster. The corpus itself is fully
  available on HuggingFace, and `src/webos_scrapper/` + `runners/` document
  the predecessor pipeline. See §(b).
- **Self-EMA v1 missing** — the original `16d_train_self_ema.py` was lost;
  `src/windom/training/sfd_self_ema.py` is v2, a superset that runs the same
  recipe. `launchers/run_train_v42_self_ema.sh` carries a note to this effect.
- **bbox convention mismatch** — dataset records store bboxes as
  **`[y1, x1, y2, x2]`** (normalized 0-1000), while scoring
  (`point_in_bbox`, hint injection, GRPO reward) uses **`[x1, y1, x2, y2]`**.
  The conversion happens inside the data collators / reward plumbing; be
  careful when writing new code against either side.
- **Label noise** — ~75% audited accuracy of the corpus labels (sidebar
  mismatches, toolbar-icon offsets dominate); see `data/README.md`.
- **Operational scripts not included** — the per-checkpoint eval wrappers and
  resume/continuation launchers used during the study were cluster-specific
  plumbing; the 13 training launchers and 3 eval templates in this repo cover
  every distinct recipe. A node-specific `nvidia-cuda-nvrtc` workaround in the
  original eval wrappers was dropped from the templates.
- **`gemma4_ready/` naming** — the Qwen-format training split lives in a
  directory named after an earlier Gemma pipeline; it is produced on the
  cluster and ships with the HF dataset download.
