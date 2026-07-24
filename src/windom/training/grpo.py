#!/usr/bin/env python3
"""
grpo_train.py (formerly 17_train_grpo.py) — GRPO training for GUI grounding on v42-500 dataset.

GUI-G2 Gaussian reward (+ parseable-output reward).
Starts from a fine-tuned checkpoint; uses gemma4_ready/train.jsonl format.

Reward design (GUI-G2 / AITOM Gaussian):
  accuracy  : exp(-½[(Δx/σx)²+(Δy/σy)²]) where σ = half-bbox-size; range (0,1]
              center→1.0, bbox-edge→0.607, 2σ-outside→0.135, no-pred→0.0
  format    : 0.1 if output contains a parseable <tool_call> coord, else 0.0
  Gaussian reward creates variance even when all 8 generations are inside bbox,
  solving the reward_std=0 dead-gradient problem of binary/linear rewards.

Coord space: bbox stored as [y1, x1, y2, x2] in absolute pixels (1680x1050).
             Official prompt → model outputs pixel coords → compared directly.

Design notes:
  - Images stored as paths in dataset, cast to datasets.Image() for lazy
    loading — avoids PIL-in-nested-dict Arrow serialization failure.
  - System role uses plain string content (not list) — Qwen template requires it.
  - {"type":"image"} bare placeholder in user content; TRL injects image from
    the top-level "image" column via prepare_multimodal_messages.
  - bbox is pre-expanded by TRL's RepeatSampler (one entry per completion),
    so zip(completions, bbox) is correct without manual expansion.
  - thinking disabled: monkey-patch processor.tokenizer.apply_chat_template so
    enable_thinking=False is always passed; matches evaluation/own_test.py / evaluation/screenspot.py.
    With no think tokens, tool_call is ~35 tokens → max_completion_length=64 suffices.
"""
from __future__ import annotations


import argparse, json, os, random, sys, threading
from pathlib import Path

import datasets as hf_datasets
import torch
from datasets import Dataset
from huggingface_hub import HfApi
from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

# ── shared utils ─────────────────────────────────────────────────────────────
from windom.core import (
    OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE,
    parse_tool_call,
    point_in_bbox,
)

SCREEN_W, SCREEN_H = 1680, 1050  # all v42-500 screenshots are this resolution


# ── dataset ───────────────────────────────────────────────────────────────────
def build_dataset(jsonl_path: Path, data_dir: Path, n: int | None, seed: int):
    rng = random.Random(seed)
    with open(jsonl_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]

    if n and n < len(rows):
        rows = rng.sample(rows, n)

    # Plain string for system role — Qwen chat template requires it, not a list.
    sys_text = OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(
        sw=SCREEN_W, sh=SCREEN_H)

    records = []
    skipped = 0
    for r in rows:
        try:
            bbox = r["bbox"]            # [y1, x1, y2, x2] absolute pixels
            img_rel = (r["images"][0] if isinstance(r.get("images"), list)
                       else r.get("image", ""))
            img_path = str(data_dir / img_rel)
            if not Path(img_path).exists():
                skipped += 1; continue

            instruction = (r["messages"][0]["content"]
                           .replace("<image>", "").strip())

            # Both roles use list content so PyArrow infers a consistent schema.
            prompt = [
                {"role": "system",
                 "content": [{"type": "text", "text": sys_text}]},
                {"role": "user",
                 "content": [{"type": "image"},
                             {"type": "text", "text": instruction}]},
            ]

            records.append({
                "prompt": prompt,
                "image":  img_path,   # path string → cast to datasets.Image() below
                "bbox":   bbox,       # [y1,x1,y2,x2] — forwarded to reward fns
            })
        except Exception:
            skipped += 1

    dataset = Dataset.from_list(records)
    # Cast to HF Image feature: lazy-loads pixels from disk, Arrow-safe.
    dataset = dataset.cast_column("image", hf_datasets.Image())
    print(f"Dataset: {len(dataset)} samples ({skipped} skipped)")
    return dataset


# ── reward functions ──────────────────────────────────────────────────────────
def _get_text(comp) -> str:
    """Extract assistant text from a TRL completion (list-of-message-dicts)."""
    if isinstance(comp, list) and comp:
        c = comp[0]
        return c.get("content", "") if isinstance(c, dict) else str(c)
    return str(comp)


def reward_accuracy(completions, bbox, **kwargs):
    """GUI-G2 Gaussian reward — score = exp(-½[(Δx/σx)²+(Δy/σy)²]).

    σx = half-width of GT bbox, σy = half-height (min 1.0 to avoid division by zero).
    Center click → 1.0; edge click → exp(-0.5)≈0.607; 2σ outside → exp(-2)≈0.135.
    No prediction → 0.0.

    Unlike binary or linear-distance rewards, this creates reward variance even
    when all 8 GRPO generations fall inside the bbox (center vs edge differ), so
    the GRPO advantage signal is non-zero and training continues making progress.

    TRL's RepeatSampler pre-expands all columns by num_generations — zip is correct.
    Bbox is [y1,x1,y2,x2] in 0-1000 normalized space; model outputs [x,y].
    """
    import math
    rewards = []
    for comp, b in zip(completions, bbox):
        text = _get_text(comp)
        pred_xy = parse_tool_call(text)
        if pred_xy is None:
            rewards.append(0.0)
            continue
        # bbox: [y1,x1,y2,x2] → unpack as [x1,y1,x2,y2]
        x1, y1, x2, y2 = float(b[1]), float(b[0]), float(b[3]), float(b[2])
        cx_gt = (x1 + x2) / 2.0
        cy_gt = (y1 + y2) / 2.0
        sigma_x = max((x2 - x1) / 2.0, 1.0)
        sigma_y = max((y2 - y1) / 2.0, 1.0)
        px, py = float(pred_xy[0]), float(pred_xy[1])
        r = math.exp(-0.5 * (((px - cx_gt) / sigma_x) ** 2 + ((py - cy_gt) / sigma_y) ** 2))
        rewards.append(r)
    return rewards


def reward_format(completions, **kwargs):
    """0.1 if output contains a parseable tool_call coordinate, else 0.0."""
    rewards = []
    for comp in completions:
        text = _get_text(comp)
        rewards.append(0.1 if parse_tool_call(text) is not None else 0.0)
    return rewards


# ── HF upload callback ────────────────────────────────────────────────────────
def _upload_bg(local_dir: Path, repo_id: str, subfolder: str):
    def _run():
        try:
            api = HfApi()
            api.upload_folder(
                folder_path=str(local_dir),
                repo_id=repo_id,
                path_in_repo=subfolder,
                repo_type="model",
            )
            print(f"  → BG upload done: {repo_id}/{subfolder}")
        except Exception as e:
            print(f"  → BG upload FAILED {repo_id}/{subfolder}: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


class HFUploadCallback(TrainerCallback):
    def __init__(self, output_dir: Path, repo_id: str, processor, step_offset: int = 0):
        self.output_dir  = output_dir
        self.repo_id     = repo_id
        self.processor   = processor
        self.step_offset = step_offset
        self._threads: list[threading.Thread] = []

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        ckpt_dir = self.output_dir / f"checkpoint-{step}"
        if not ckpt_dir.exists():
            return
        self.processor.save_pretrained(str(ckpt_dir))
        for t in self._threads:
            if t.is_alive():
                t.join()
        hf_name = f"checkpoint-{step + self.step_offset}"
        self._threads.append(_upload_bg(ckpt_dir, self.repo_id, hf_name))

    def on_train_end(self, args, state, control, **kwargs):
        for t in self._threads:
            if t.is_alive():
                t.join()


# ── main ──────────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",        required=True)
    ap.add_argument("--subfolder",    default="")
    ap.add_argument("--data-dir",     required=True, type=Path)
    ap.add_argument("--train-file",   default="gemma4_ready/train.jsonl")
    ap.add_argument("--n",            type=int,   default=None,
                    help="Subsample N examples (recommend <=8000 for RAM)")
    ap.add_argument("--output-dir",   required=True, type=Path)
    ap.add_argument("--hf-repo",      default="")
    ap.add_argument("--epochs",       type=int,   default=1)
    ap.add_argument("--batch-size",   type=int,   default=1)
    ap.add_argument("--grad-accum",   type=int,   default=4)
    ap.add_argument("--num-gen",      type=int,   default=8)
    ap.add_argument("--max-comp-len", type=int,   default=64,
                    help="64 handles tool_call (~35tok); thinking disabled so no think tokens")
    ap.add_argument("--lr",           type=float, default=2e-6)
    ap.add_argument("--temperature",  type=float, default=1.0)
    ap.add_argument("--beta",         type=float, default=0.0)
    ap.add_argument("--epsilon",      type=float, default=0.2)
    ap.add_argument("--save-steps",   type=int,   default=50)
    ap.add_argument("--step-offset",  type=int,   default=0,
                    help="Add this to global_step when naming HF checkpoint folders (e.g. 550 to continue from cp550)")
    ap.add_argument("--log-every",    type=int,   default=1)
    ap.add_argument("--seed",         type=int,   default=42)
    ap.add_argument("--wandb",        action="store_true")
    ap.add_argument("--wandb-project",  default="webos-gui-grounding")
    ap.add_argument("--wandb-run-name", default="v42-grpo")
    args = ap.parse_args(argv)

    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        os.environ["WANDB_RUN_NAME"] = args.wandb_run_name
    else:
        os.environ["WANDB_DISABLED"] = "true"

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sub_kw = {"subfolder": args.subfolder} if args.subfolder else {}
    print(f"Loading: {args.model}" + (f"/{args.subfolder}" if args.subfolder else ""))
    processor = AutoProcessor.from_pretrained(args.model, **sub_kw)
    processor.tokenizer.padding_side = "left"
    # Disable Qwen3 thinking — matches eval scripts (evaluation/own_test.py, evaluation/screenspot.py).
    # Monkey-patch the instance so TRL's internal apply_chat_template calls inherit this.
    _orig_act = processor.tokenizer.apply_chat_template
    def _no_think_act(*args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return _orig_act(*args, **kwargs)
    processor.tokenizer.apply_chat_template = _no_think_act

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, **sub_kw)


    train_jsonl = args.data_dir / args.train_file
    dataset = build_dataset(train_jsonl, args.data_dir, n=args.n, seed=args.seed)

    config = GRPOConfig(
        num_generations=args.num_gen,
        generation_batch_size=args.num_gen,
        max_completion_length=args.max_comp_len,
        temperature=args.temperature,
        beta=args.beta,
        epsilon=args.epsilon,
        loss_type="dapo",
        scale_rewards="group",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=args.log_every,
        save_steps=args.save_steps,
        output_dir=str(args.output_dir),
        seed=args.seed,
        remove_unused_columns=False,
        report_to="wandb" if args.wandb else "none",
    )

    callbacks = []
    if args.hf_repo:
        callbacks.append(HFUploadCallback(args.output_dir, args.hf_repo, processor, step_offset=args.step_offset))

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[reward_accuracy, reward_format],
        args=config,
        train_dataset=dataset,
        callbacks=callbacks,
    )

    print(f"GRPO start: {len(dataset)} samples, G={args.num_gen}, "
          f"lr={args.lr}, beta={args.beta}, max_comp={args.max_comp_len}")
    trainer.train()

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    if args.hf_repo:
        print("Uploading final to HF...")
        _upload_bg(final_dir, args.hf_repo, "final").join()

    print("GRPO TRAINING DONE")


if __name__ == "__main__":
    main()
