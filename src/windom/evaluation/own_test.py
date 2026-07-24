#!/usr/bin/env python3
"""
own_test.py (formerly eval_quick.py) — minimal smoke-eval on a checkpoint.

Loads a checkpoint, runs inference on N val samples, prints prediction vs GT.
Designed to NOT disrupt a concurrent training run: bf16, no_grad, bs=1.

Usage:
    python -m windom eval-own \\
        --checkpoint Chengheng/webos-v42-4b-hint --subfolder checkpoint-200 \\
        --data-path data/win11react_v42_500/gemma4_ready/test.jsonl \\
        --n 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
torch.backends.cuda.enable_cudnn_sdp(False)  # avoid cuDNN frontend errors on some nodes
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from windom.core import (
    GROUNDING_SYSTEM_PROMPT_QWEN,
    OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE,
    parse_tool_call,
    point_in_bbox,
)


def load_samples(path: Path, n: int | None, seed: int = 42):
    """Detect format: .jsonl (one obj/line, val/train) vs .json (list, test).

    When n is set, samples are drawn via seeded random shuffle so the same
    n records are always selected across different model evals on the same file.
    """
    import random
    samples = []
    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                s = json.loads(line)
                inst = s["messages"][0]["content"].replace("<image>", "").strip()
                samples.append({
                    "image": s["images"][0],
                    "instruction": inst,
                    "bbox": s["bbox"],          # [y1, x1, y2, x2] storage convention
                    "task_type": s.get("task_type", "?"),
                })
    else:  # .json list
        data = json.load(open(path))
        for s in data:
            inst = s.get("_crisp_prompt") or s.get("elem_text", "")
            samples.append({
                "image": s["image"],
                "instruction": inst,
                "bbox": s["bbox"],              # [y1, x1, y2, x2] storage convention
                "task_type": s.get("task_type", "?"),
            })
    if n and n < len(samples):
        rng = random.Random(seed)
        samples = rng.sample(samples, n)
    return samples


def build_prompt(processor, instruction, official_prompt=False, image_w=None,
                  image_h=None, hint_bbox_xyxy=None):
    """If hint_bbox_xyxy is provided (in 0-1000 norm), append a teacher-style
    hint after the instruction with ±30 jitter in normalized space."""
    hint_text = ""
    if hint_bbox_xyxy is not None:
        import random
        x1, y1, x2, y2 = hint_bbox_xyxy
        def j(v): return int(max(0, min(1000, v + random.randint(-30, 30))))
        hx1, hy1, hx2, hy2 = j(x1), j(y1), j(x2), j(y2)
        hint_text = (f"\nHint: the target element is approximately in the region "
                     f"[{hx1}, {hy1}, {hx2}, {hy2}] (xmin, ymin, xmax, ymax).\n"
                     f"Now answer with the tool call only:")

    if official_prompt:
        sys_text = OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(
            sw=image_w or 1000, sh=image_h or 1000)
        messages = [
            {"role": "system",
             "content": [{"type": "text", "text": sys_text}]},
            {"role": "user",
             "content": [{"type": "image"},
                         {"type": "text", "text": instruction + hint_text}]},
        ]
    else:
        user_text = (f"{GROUNDING_SYSTEM_PROMPT_QWEN}\n\n{instruction}\n"
                     f"Output ONLY the tool call. Do NOT reason, explain, "
                     f"or add anything else." if not hint_text
                     else f"{GROUNDING_SYSTEM_PROMPT_QWEN}\n\n{instruction}{hint_text}")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": user_text}]}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--subfolder", default="",
                    help="HF repo subfolder containing the model files (e.g. 'final')")
    ap.add_argument("--data-path", type=Path, required=True,
                    help="Either a .jsonl (val/train) or .json (test) file")
    ap.add_argument("--n", type=int, default=None,
                    help="Limit to first N samples; None = all")
    ap.add_argument("--batch-size", type=int, default=4,
                    help="Inference batch size (default 4)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--official-prompt", action="store_true",
                    help="Use the official ScreenSpot-Pro prompt format "
                         "(system role + <tools> JSON schema). Matches the "
                         "format that --official-prompt training uses.")
    ap.add_argument("--hint", action="store_true",
                    help="Append teacher-style hint after instruction: "
                         "GT bbox xyxy with ±30 jitter (0-1000 norm). "
                         "Use to measure teacher's correctness rate.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verbose-each", action="store_true",
                    help="Print every sample's prediction (default: aggregate only)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Path to write per-sample JSONL output. Default: "
                         "<data_path>.<checkpoint_basename>.preds.jsonl")
    args = ap.parse_args(argv)

    if args.out is None:
        ckpt_tag = str(args.checkpoint).rstrip("/").split("/")[-1].replace("/", "_")
        args.out = args.data_path.with_suffix(f".{ckpt_tag}.preds.jsonl")

    print(f"Loading checkpoint: {args.checkpoint}" + (f" (subfolder={args.subfolder})" if args.subfolder else ""))
    sub_kw = {"subfolder": args.subfolder} if args.subfolder else {}
    processor = AutoProcessor.from_pretrained(args.checkpoint, **sub_kw)
    # Left-pad so all sequences in a batch end at the same position — generate()
    # then returns new tokens starting at inputs["input_ids"].shape[1] for all.
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="eager", **sub_kw,
    )
    model.eval()
    print(f"  model on {args.device}, dtype={model.dtype}, batch_size={args.batch_size}")

    samples = load_samples(args.data_path, args.n)
    print(f"  loaded {len(samples)} samples from {args.data_path}")
    print(f"  per-sample output: {args.out}")
    out_f = open(args.out, "w")

    n_correct = 0
    n_no_pred = 0
    i_global = 0

    for batch_start in range(0, len(samples), args.batch_size):
        batch = samples[batch_start: batch_start + args.batch_size]

        # Build per-sample prompts and load images.
        prompts, images, gt_bboxes, meta = [], [], [], []
        for s in batch:
            img_path = s["image"]
            if not Path(img_path).exists():
                # JSONL lives at <dataset_root>/<split_dir>/<file>.jsonl;
                # image paths in it are relative to <dataset_root>.
                img_path = str(args.data_path.parent.parent / img_path)
            image = Image.open(img_path).convert("RGB")
            b = s["bbox"]
            gt_bbox = [b[1], b[0], b[3], b[2]]   # [y1,x1,y2,x2] → [x1,y1,x2,y2]
            hint_bbox = gt_bbox if args.hint else None
            prompts.append(build_prompt(processor, s["instruction"],
                                          official_prompt=args.official_prompt,
                                          image_w=image.width, image_h=image.height,
                                          hint_bbox_xyxy=hint_bbox))
            images.append(image)
            gt_bboxes.append(gt_bbox)
            meta.append(s)

        inputs = processor(
            text=prompts, images=images, return_tensors="pt", padding=True,
        ).to(args.device)

        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, eos_token_id=processor.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for b_idx, (s, gt_bbox, image) in enumerate(zip(meta, gt_bboxes, images)):
            new_tokens = gen[b_idx, input_len:]
            response = processor.tokenizer.decode(new_tokens, skip_special_tokens=False)
            pred_xy = parse_tool_call(response)
            ok = point_in_bbox(pred_xy, gt_bbox)
            if ok: n_correct += 1
            if pred_xy is None: n_no_pred += 1

            out_f.write(json.dumps({
                "idx": i_global,
                "image_path": s["image"],
                "image_dim_wh": [image.size[0], image.size[1]],
                "instruction": s["instruction"],
                "task_type": s.get("task_type", "?"),
                "n_input_tokens": input_len,
                "bbox_raw_dataset": list(s["bbox"]),
                "gt_bbox_xyxy": gt_bbox,
                "response": response,
                "n_response_tokens": int(new_tokens.shape[0]),
                "pred_xy": pred_xy,
                "no_pred": pred_xy is None,
                "click_in_gt": bool(ok),
            }) + "\n")
            i_global += 1
            cum = 100.0 * n_correct / i_global
            print(f"step {i_global}/{len(samples)} ok={ok} pred={pred_xy} "
                  f"cum_acc={cum:.1f}% np={n_no_pred} ntok={int(new_tokens.shape[0])}",
                  flush=True)
            if args.verbose_each:
                print(f"  inst: {s['instruction'][:60]}  GT={gt_bbox}  "
                      f"resp={response[:120]!r}", flush=True)

        out_f.flush()
        if i_global % 50 == 0 or i_global == len(samples):
            print(f"  [{i_global}/{len(samples)}]  acc={100.0*n_correct/i_global:.1f}%"
                  f"  no_pred={n_no_pred}", flush=True)

    out_f.close()
    acc = 100.0 * n_correct / len(samples)
    print(f"\n=== Final: {n_correct}/{len(samples)} = {acc:.2f}% click-accuracy ===")
    print(f"  parse failures (no tool_call in output): {n_no_pred}/{len(samples)}")
    print(f"  per-sample predictions saved to: {args.out}")


if __name__ == "__main__":
    main()
