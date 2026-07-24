#!/usr/bin/env python3
"""sft.py (formerly sft_train.py) — plain full-FT SFT for Qwen3.5-VL on grounding data.

Ablation baseline for the 16d filtered-distillation runs. Same dataset,
same student model, same prompt format (system + user + STUDENT_NO_REASON_SUFFIX),
same image handling, same save/HF-upload contract (`final/` subfolder).

Differences vs sfd_4b.py (formerly 16d_train_filtered_distill.py):
  - no teacher, no EMA, no KL, no rejection sampling
  - standard next-token CE loss on the GT response only
    (prompt + image tokens masked with -100)

Usage:
    python -m windom train-sft \\
        --model Qwen/Qwen3.5-2B \\
        --data-dir data/win11react_v42_500/gemma4_ready \\
        --output-dir checkpoints/v42_sft \\
        --epochs 2 --batch_size 2 --grad_accum 16 --lr 5e-6 \\
        --save-steps 200 --hf-repo Chengheng/webos-v42-sft --wandb
"""
from __future__ import annotations

import argparse
import math
import os
import threading
from pathlib import Path

import torch


# ─── Background HF upload helper (non-blocking) ────────────────────────────
# upload_folder is synchronous; on a slow / flaky link it can deadlock the
# training loop. We push every checkpoint in a daemon thread so training
# proceeds immediately. At end of training we join all in-flight threads.
_upload_threads: "list[threading.Thread]" = []

def _bg_upload(ck_path: Path, repo_id: str, path_in_repo: str,
                commit_msg: str, token: str | None) -> None:
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id, exist_ok=True, repo_type="model")
        api.upload_folder(
            folder_path=str(ck_path),
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            commit_message=commit_msg,
        )
        print(f"  → BG upload done: {repo_id}/{path_in_repo}", flush=True)
    except Exception as e:
        print(f"  WARN BG upload failed for {path_in_repo}: {e}", flush=True)

def schedule_bg_upload(ck_path: Path, repo_id: str, path_in_repo: str,
                        commit_msg: str) -> None:
    t = threading.Thread(
        target=_bg_upload,
        args=(ck_path, repo_id, path_in_repo, commit_msg,
              os.environ.get("HF_TOKEN")),
        daemon=True,
    )
    t.start()
    _upload_threads.append(t)

def join_bg_uploads(timeout_per: int = 600) -> None:
    if not _upload_threads:
        return
    print(f"Waiting for {len(_upload_threads)} background upload(s) to finish "
          f"(timeout {timeout_per}s each) ...", flush=True)
    for t in _upload_threads:
        t.join(timeout=timeout_per)
        if t.is_alive():
            print(f"  WARN upload thread still running after timeout; "
                  f"continuing without waiting", flush=True)

from windom.core import GROUNDING_SYSTEM_PROMPT_QWEN, build_dataset

STUDENT_NO_REASON_SUFFIX = (
    "\nOutput ONLY the tool call. Do NOT reason, explain, or add anything else."
)


class SFTCollator:
    """Tokenize prompt+response by concatenation; mask prompt positions in labels."""
    def __init__(self, processor, max_length: int = 2048,
                  official_prompt: bool = False):
        self.processor = processor
        self.max_length = max_length
        self.official_prompt = official_prompt

    def __call__(self, features):
        from PIL import Image as PILImage

        tok = getattr(self.processor, "tokenizer", self.processor)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

        encs = []
        gt_ids_list = []

        for f in features:
            messages = f["messages"]
            img_raw = f["images"][0]
            image = img_raw.convert("RGB") if hasattr(img_raw, "convert") \
                    else PILImage.open(img_raw).convert("RGB")

            # Strip assistant turn from messages, then append STUDENT_NO_REASON_SUFFIX
            # to the user's text content (matches 16d student-side prompt).
            # Skip the suffix under official prompt — system already specifies
            # tool-call-only behaviour.
            student_msgs = [m for m in messages if m.get("role") != "assistant"]
            if not self.official_prompt:
                for m in student_msgs:
                    if m.get("role") == "user":
                        for c in m.get("content", []):
                            if isinstance(c, dict) and c.get("type") == "text":
                                if STUDENT_NO_REASON_SUFFIX.strip() not in c.get("text", ""):
                                    c["text"] = c.get("text", "") + STUDENT_NO_REASON_SUFFIX
                                break
                        break

            # Pull GT response text from the assistant turn.
            gt_text = ""
            for m in messages:
                if m.get("role") == "assistant":
                    for p in m.get("content", []):
                        if isinstance(p, dict) and p.get("type") == "text":
                            gt_text = p.get("text", ""); break
                    break

            prompt_text = self.processor.apply_chat_template(
                student_msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            p_enc = self.processor(
                text=[prompt_text], images=[image], return_tensors="pt",
                padding=False)

            gt_ids = tok(gt_text, add_special_tokens=False,
                         return_tensors="pt")["input_ids"][0]
            if im_end is not None and im_end >= 0 and gt_ids[-1].item() != im_end:
                gt_ids = torch.cat([gt_ids, torch.tensor([im_end])])

            encs.append(p_enc)
            gt_ids_list.append(gt_ids)

        # Build per-sample full sequences (prompt + response), labels mask prompt.
        full_ids, full_am, full_lbl, full_mm = [], [], [], []
        has_mm = "mm_token_type_ids" in encs[0]
        for i, e in enumerate(encs):
            p_ids = e["input_ids"][0]
            p_am  = e["attention_mask"][0]
            g_ids = gt_ids_list[i]
            ids = torch.cat([p_ids, g_ids])
            am  = torch.cat([p_am, torch.ones_like(g_ids)])
            lbl = torch.cat([
                torch.full((p_ids.shape[0],), -100, dtype=ids.dtype),
                g_ids,
            ])
            full_ids.append(ids); full_am.append(am); full_lbl.append(lbl)
            if has_mm:
                p_mm = e["mm_token_type_ids"][0]
                mm = torch.cat([p_mm, torch.zeros(g_ids.shape[0], dtype=p_mm.dtype)])
                full_mm.append(mm)

        max_len = max(t.shape[0] for t in full_ids)
        def _pad_right(tensors, val):
            out = []
            for t in tensors:
                n = t.shape[0]
                if n < max_len:
                    t = torch.cat([t, torch.full((max_len - n,), val, dtype=t.dtype)])
                out.append(t)
            return torch.stack(out)

        out = {
            "input_ids": _pad_right(full_ids, pad_id),
            "attention_mask": _pad_right(full_am, 0),
            "labels": _pad_right(full_lbl, -100),
        }
        if has_mm:
            out["mm_token_type_ids"] = _pad_right(full_mm, 0)

        # Image features (Qwen3.5-VL: pixel_values is flat-cat across batch).
        all_pix = [e["pixel_values"] for e in encs if e.get("pixel_values") is not None]
        if all_pix:
            out["pixel_values"] = torch.cat(all_pix, dim=0)
        out["image_grid_thw"] = torch.stack([e["image_grid_thw"][0] for e in encs])
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="Stop after this many optimizer steps past the resume point")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--unfreeze-vision", action="store_true",
                    help="Train the vision tower too (default: frozen).")
    ap.add_argument("--official-prompt", action="store_true",
                    help="Use the official ScreenSpot-Pro prompt format "
                         "(system role + <tools> JSON schema, pixel-coord targets).")
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--subfolder", default="",
                    help="HF repo subfolder containing the model weights to "
                         "warm-start from (e.g. 'checkpoint-300'). When set, "
                         "also tries to restore optimizer/scheduler/global_step "
                         "from training_state.pt in the same subfolder.")
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", type=str, default="webos-gui-grounding")
    ap.add_argument("--wandb-run-name", type=str, default=None)
    args = ap.parse_args(argv)

    if args.wandb:
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_run_name:
            os.environ["WANDB_NAME"] = args.wandb_run_name
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                       config=vars(args))
        except Exception as e:
            print(f"  wandb init failed: {e}; continuing without")

    from transformers import AutoProcessor, AutoModelForImageTextToText

    sub_kw = {"subfolder": args.subfolder} if args.subfolder else {}
    print(f"Loading {args.model}" + (f" (subfolder={args.subfolder})" if args.subfolder else "") + " in bf16 (full SFT) ...")
    processor = AutoProcessor.from_pretrained(args.model, **sub_kw)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", **sub_kw,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if not args.unfreeze_vision:
        n_frozen = 0
        for n, p in model.named_parameters():
            if any(tag in n for tag in ("vision", "visual", "patch_embed")):
                p.requires_grad = False
                n_frozen += p.numel()
        print(f"  vision/visual params frozen: {n_frozen/1e6:.1f} M")

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  trainable: {n_train/1e9:.3f} B / {n_total/1e9:.3f} B "
          f"({100*n_train/n_total:.1f}%)")

    print(f"Loading dataset: {args.data_dir}")
    train_ds = build_dataset(args.data_dir / "train.jsonl", processor,
                             max_samples=args.max_samples, family="qwen",
                             official_prompt=args.official_prompt)
    print(f"  train={len(train_ds)}")
    collator = SFTCollator(processor, max_length=args.max_seq_length,
                            official_prompt=args.official_prompt)

    from torch.utils.data import DataLoader
    dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=collator, num_workers=0)

    total_steps = (len(dl) // args.grad_accum) * args.epochs
    warmup_steps = max(int(args.warmup_ratio * total_steps), 10)
    print(f"  total_steps={total_steps} warmup={warmup_steps}")

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0,
    )
    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    sched = LambdaLR(optim, lr_lambda)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    if args.subfolder:
        try:
            from huggingface_hub import hf_hub_download
            state_file = hf_hub_download(
                repo_id=str(args.model),
                filename="training_state.pt",
                subfolder=args.subfolder,
                token=os.environ.get("HF_TOKEN"),
            )
            ts = torch.load(state_file, map_location="cpu")
            optim.load_state_dict(ts["optimizer"])
            sched.load_state_dict(ts["scheduler"])
            global_step = int(ts["global_step"])
            print(f"  → resumed: global_step={global_step}, lr={sched.get_last_lr()[0]:.2e}")
        except Exception as e:
            print(f"  NOTE: no training_state.pt at {args.model}/{args.subfolder} ({type(e).__name__}); "
                  f"warm-start from weights only, fresh optimizer/scheduler.")

    start_global_step = global_step
    accum = 0
    loss_sum = 0.0
    log_window_steps = 0
    for epoch in range(args.epochs):
        for batch in dl:
            device = next(model.parameters()).device
            dtype = model.dtype
            kw = dict(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
                image_grid_thw=batch["image_grid_thw"].to(device),
            )
            if batch.get("pixel_values") is not None:
                kw["pixel_values"] = batch["pixel_values"].to(device, dtype=dtype)
            if "mm_token_type_ids" in batch:
                kw["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

            out = model(**kw)
            loss = out.loss
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
            accum += 1

            if accum == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )
                optim.step(); sched.step(); optim.zero_grad()
                global_step += 1
                accum = 0
                log_window_steps += 1

                if global_step % args.log_every == 0:
                    avg = loss_sum / (args.grad_accum * log_window_steps)
                    print(f"step {global_step}/{total_steps} "
                          f"loss_ce={avg:.4f} lr={sched.get_last_lr()[0]:.2e}",
                          flush=True)
                    if args.wandb:
                        try:
                            import wandb
                            wandb.log({"loss_ce": avg,
                                       "lr": sched.get_last_lr()[0]},
                                      step=global_step)
                        except Exception:
                            pass
                    loss_sum = 0.0
                    log_window_steps = 0

                if args.max_steps and (global_step - start_global_step) >= args.max_steps:
                    break  # inner batch loop

                if global_step % args.save_steps == 0:
                    ck = args.output_dir / f"checkpoint-{global_step}"
                    ck.mkdir(exist_ok=True)
                    model.save_pretrained(ck)
                    processor.save_pretrained(ck)
                    torch.save({
                        "optimizer": optim.state_dict(),
                        "scheduler": sched.state_dict(),
                        "global_step": global_step,
                    }, ck / "training_state.pt")
                    print(f"  → saved {ck} (with training_state.pt)")
                    if args.hf_repo:
                        # Non-blocking upload — training continues immediately.
                        schedule_bg_upload(
                            ck, args.hf_repo,
                            f"checkpoint-{global_step}",
                            f"checkpoint-{global_step}")

        if args.max_steps and (global_step - start_global_step) >= args.max_steps:
            break  # outer epoch loop

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Training done. Final model → {args.output_dir}")
    if args.hf_repo:
        schedule_bg_upload(args.output_dir, args.hf_repo,
                            "final", "final SFT model")
    join_bg_uploads(timeout_per=900)


if __name__ == "__main__":
    main()
