#!/usr/bin/env python3
"""
osworld_g.py (formerly eval_osworld_g.py) — Evaluate GUI grounding model on OSWorld-G benchmark.

Dataset  : MMInstruction/OSWorld-G (HuggingFace, 510 test samples)
           Images are 1920×1080 or 1280×720; bbox stored as absolute pixels.
Metric   : point-in-bbox accuracy (OSWorld-G official protocol).
           For polygon: ray-casting containment. For refusal: skip (counted separately).

Prompt   : OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE with actual image w×h.
           Same system prompt as SS-Pro official eval (windom.core.prompts).
Parse    : parse_tool_call → [px, py] in 0-1000 space.
           GT is normalized pixel→0-1000 for comparison (our models output 0-1000).
"""

import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import torch
torch.backends.cuda.enable_cudnn_sdp(False)  # avoid cuDNN frontend errors on some nodes
from transformers import AutoModelForImageTextToText, AutoProcessor

# ── shared utils ─────────────────────────────────────────────────────────────
from windom.core import (
    OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE,
    parse_tool_call,
    point_in_bbox,
)


def point_in_polygon(pt, flat_coords):
    """Ray-casting containment for polygon stored as [x0,y0,x1,y1,...]."""
    if pt is None or not flat_coords:
        return False
    px, py = float(pt[0]), float(pt[1])
    n = len(flat_coords) // 2
    verts = [(flat_coords[i*2], flat_coords[i*2+1]) for i in range(n)]
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]; xj, yj = verts[j]
        if ((yi > py) != (yj > py)) and (px < (xj-xi)*(py-yi)/(yj-yi)+xi):
            inside = not inside
        j = i
    return inside


def is_hit(pred_xy, sample, img_w, img_h):
    """True iff prediction is correct per OSWorld-G protocol.

    pred_xy is in 0-1000 normalized space (our model output).
    GT coordinates are in absolute pixels — normalized to 0-1000 for comparison.
    """
    box_type = sample["box_type"]
    coords   = sample["box_coordinates"]

    if box_type == "refusal":
        if pred_xy is None:
            return True
        return pred_xy[0] < 0 and pred_xy[1] < 0

    if pred_xy is None:
        return False

    if box_type == "bbox":
        mb = sample.get("mimo_bbox")
        if mb and len(mb) == 4:
            # Normalize pixel GT to 0-1000 to match model output space
            gt_norm = [mb[0]*1000.0/img_w, mb[1]*1000.0/img_h,
                       mb[2]*1000.0/img_w, mb[3]*1000.0/img_h]
            return point_in_bbox(pred_xy, gt_norm)
        x, y, w, h = coords
        gt_norm = [x*1000.0/img_w, y*1000.0/img_h,
                   (x+w)*1000.0/img_w, (y+h)*1000.0/img_h]
        return point_in_bbox(pred_xy, gt_norm)

    if box_type == "polygon":
        # Normalize polygon coords to 0-1000
        norm_coords = [v * 1000.0 / (img_w if k % 2 == 0 else img_h)
                       for k, v in enumerate(coords)]
        return point_in_polygon(pred_xy, norm_coords)

    return False


# ── GUI type → capability category mapping (from OSWorld-G paper) ─────────────
_TEXT_MATCH   = {"Label"}
_ELEM_RECOG   = {"Icon", "Image", "Button"}
_LAYOUT       = {"Tab", "Menu Bar", "Toolbar", "Dropdown", "Dialog",
                 "Sidebar", "Panel", "List", "Menu Item", "Grid",
                 "Tree", "Accordion", "Tooltip", "Breadcrumb",
                 "Status Bar", "Progress Bar", "Tag"}
_FINE_GRAINED = {"Slider", "Checkbox", "Toggle", "Text Field", "Table",
                 "Scroll Bar", "Spinner", "Radio Button", "Date Picker",
                 "Color Picker", "Rating", "Switch"}

def gui_category(gui_types, box_type):
    if box_type == "refusal":
        return "refusal"
    types = set(gui_types or [])
    if types & _FINE_GRAINED:  return "fine_grained"
    if types & _LAYOUT:        return "layout"
    if types & _ELEM_RECOG:    return "element_recog"
    if types & _TEXT_MATCH:    return "text_matching"
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",     required=True)
    ap.add_argument("--subfolder",      default="")
    ap.add_argument("--out",            required=True, type=Path)
    ap.add_argument("--batch-size",     type=int, default=1,
                    help="Keep 1 — images have varying resolutions")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device",         default="cuda")
    ap.add_argument("--hf-dataset",     default="MMInstruction/OSWorld-G")
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    sub_kw = {"subfolder": args.subfolder} if args.subfolder else {}
    print(f"Loading: {args.checkpoint}" + (f"/{args.subfolder}" if args.subfolder else ""))
    processor = AutoProcessor.from_pretrained(args.checkpoint, **sub_kw)
    processor.tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, **sub_kw).to(args.device)
    model.eval()

    print(f"Loading dataset: {args.hf_dataset} ...")
    from datasets import load_dataset
    ds = load_dataset(args.hf_dataset, split="test")
    print(f"  {len(ds)} samples")

    total = correct = 0
    cat_total   = defaultdict(int)
    cat_correct = defaultdict(int)

    # Resume: skip samples already written to --out
    done_ids = set()
    if args.out.exists():
        for line in args.out.open():
            try:
                r = json.loads(line)
                done_ids.add(r["id"])
                total += 1; correct += int(r["hit"])
                cat_total[r["category"]] += 1; cat_correct[r["category"]] += int(r["hit"])
            except: pass
        if done_ids:
            print(f"Resuming: {len(done_ids)} already done, {len(ds)-len(done_ids)} remaining")

    out_f = open(args.out, "a" if done_ids else "w")

    for i, sample in enumerate(ds):
        sid = sample.get("id", str(i))
        if sid in done_ids:
            continue
        image = sample["image"].convert("RGB")
        w, h  = image.size

        sys_text = OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(sw=w, sh=h)
        messages = [
            {"role": "system",
             "content": [{"type": "text", "text": sys_text}]},
            {"role": "user",
             "content": [{"type": "image"},
                          {"type": "text", "text": sample["instruction"]}]},
        ]
        # Mirror SS-Pro eval: call apply_chat_template with enable_thinking=False
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = processor(text=[prompt], images=[image],
                           return_tensors="pt", padding=False).to(args.device)

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        response = processor.tokenizer.decode(new_tokens, skip_special_tokens=False)

        pred_xy  = parse_tool_call(response)
        hit      = is_hit(pred_xy, sample, w, h)
        cat      = gui_category(sample.get("GUI_types", []), sample["box_type"])

        total += 1; correct += int(hit)
        cat_total[cat] += 1; cat_correct[cat] += int(hit)

        out_f.write(json.dumps({
            "id":          sid,
            "instruction": sample["instruction"],
            "box_type":    sample["box_type"],
            "image_size":  [w, h],
            "pred":        list(pred_xy) if pred_xy else None,
            "hit":         hit,
            "category":    cat,
            "response":    response,
        }) + "\n")
        out_f.flush()

        if (i+1) % 50 == 0 or (i+1) == len(ds):
            print(f"  [{i+1}/{len(ds)}] acc={100*correct/total:.1f}%", flush=True)

    out_f.close()

    print(f"\n{'='*50}")
    print(f"OSWorld-G FINAL: {correct}/{total} = {100*correct/total:.2f}%")
    print(f"\nPer-category breakdown:")
    for cat in ["text_matching","element_recog","layout","fine_grained","refusal","other"]:
        if cat_total[cat]:
            print(f"  {cat:<20} {cat_correct[cat]:>4}/{cat_total[cat]:<4}"
                  f" = {100*cat_correct[cat]/cat_total[cat]:.1f}%")


if __name__ == "__main__":
    main()
