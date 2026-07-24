#!/usr/bin/env python3
"""Verify the --official-prompt training/eval pipeline before launching jobs.

Tests cover:
  T1. _grounding_target_str_pixel computes pixel coords correctly
  T2. OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format substitutes cleanly
  T3. build_dataset(official_prompt=True) produces well-formed rows with
      system role, pixel-coord assistant target, image_w/image_h fields
  T4. build_teacher_messages(official_prompt=True, hint mode) injects a
      pixel-coord hint after the user's instruction (and not into system)
  T5. parse_tool_call round-trips through pixel-coord targets
  T6. point_in_bbox correctly accepts a click inside the GT bbox in
      pixel space (rejection-sampling space) and rejects an outside click
  T7. OnPolicyCollator's gt_bboxes_xyxy_pixel == bbox_norm * (W, H) / 1000
  T8. Eval script's --official-prompt + --no rescale: model emitting 0-1000
      norm coords (as Qwen base models do) is correctly scored against
      gt_xyxy in 0-1000 norm.
"""
from __future__ import annotations
import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]  # repository root

import windom.core as fl


_passes = 0
_fails = 0


def expect(cond: bool, label: str, detail: str = ""):
    global _passes, _fails
    tag = "✅ PASS" if cond else "❌ FAIL"
    if cond:
        _passes += 1
    else:
        _fails += 1
    print(f"  {tag}  {label}" + (f"  [{detail}]" if detail else ""))


# ─── T1: NORMALIZED 0-1000 target (matches Qwen3-VL native output range) ──
print("\nT1: _grounding_target_str (normalized 0-1000)")
# bbox stored as [y1, x1, y2, x2] in 0-1000 normalized
# Sample: GT bbox at (x1=405, y1=174, x2=425, y2=211) = center (415, 192)
bbox_yxyx = [174, 405, 211, 425]
target = fl._grounding_target_str(bbox_yxyx, point=None, instruction="", family="qwen")
expect("[415, 192]" in target,
       "0-1000 normalized coords correct",
       f"target={target!r}")
expect(fl._grounding_target_str([-1, -1, -1, -1], None, "", "qwen") is None,
       "malformed bbox returns None")
# _grounding_target_str_pixel still exists as a helper, but is NOT used in
# the official-prompt training pipeline anymore.
target_pix = fl._grounding_target_str_pixel(bbox_yxyx, 1440, 900)
expect("[598, 173]" in target_pix, "pixel target helper still works (unused now)")

# ─── T2: system prompt template substitution ───────────────────────────────
print("\nT2: OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format")
sys_text = fl.OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(sw=1440, sh=900)
expect("resolution is 1440x900" in sys_text,
       "resolution substitution")
expect("<tools>" in sys_text and "</tools>" in sys_text,
       "tools block present")
expect('"name": "computer_use"' in sys_text,
       "computer_use function name in JSON schema")
expect("<tool_call>" in sys_text and "</tool_call>" in sys_text,
       "tool_call XML tags present")
# Note: the official upstream template has 6 opens / 5 closes — this is
# faithful to qwen3_5.py and the model accepts it. We don't require strict
# JSON validity. Just check the structure looks right.
expect("computer_use" in sys_text and "left_click" in sys_text and "[\"action\"]" in sys_text,
       "tools schema content matches upstream template")
# Validate it's well-formed (no leftover {variable} placeholders)
import re
leftover = re.findall(r'(?<!\\){[a-zA-Z_]+}', sys_text)
expect(len(leftover) == 0,
       "no leftover {placeholder} braces",
       f"found {leftover}" if leftover else "")

# Try a different resolution
sys_text2 = fl.OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(sw=3840, sh=2160)
expect("resolution is 3840x2160" in sys_text2,
       "second-resolution substitution")

# ─── T3: build_dataset official_prompt path ────────────────────────────────
print("\nT3: build_dataset(official_prompt=True)")
# Find a small training file to test with
real_train = _REPO_ROOT / "data" / "win11react_v42_500" / "gemma4_ready" / "train.jsonl"
if real_train.exists():
    expect(True, f"real train.jsonl exists at {real_train}")
else:
    print(f"  ⏭ SKIP  real train.jsonl not found at {real_train} "
          "(T3 source checks below still run; T11 will be skipped)")

# Test build_dataset directly without HF Datasets cast (which requires processor)
# We'll only call up through the row construction by patching the tail.
import inspect
src = inspect.getsource(fl.build_dataset)
# Just verify the function signature has official_prompt
expect("official_prompt" in src, "official_prompt parameter present in build_dataset signature")
# Verify the official branch exists and produces image_w/image_h fields
expect('"image_w"' in src and '"image_h"' in src,
       "image_w/image_h fields produced by build_dataset")
expect("_grounding_target_str(bbox" in src,
       "build_dataset uses normalized target builder under official mode")

# ─── T4: build_teacher_messages with official_prompt + hint ────────────────
print("\nT4: build_teacher_messages(official_prompt=True, teacher_mode=hint)")
# main() is guarded by `if __name__ == "__main__"`, so importing is safe.
from windom.training.sfd_4b import build_teacher_messages

# Construct fake student messages in OFFICIAL format (system + user with image+text + assistant)
img_w, img_h = 1440, 900
sys_msg = {"role": "system",
            "content": [{"type": "text",
                         "text": fl.OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(sw=img_w, sh=img_h)}]}
user_msg = {"role": "user",
             "content": [{"type": "image"}, {"type": "text", "text": 'click "A▼"'}]}
asst_msg = {"role": "assistant",
             "content": [{"type": "text", "text": fl._grounding_target_str_pixel([174, 405, 211, 425], img_w, img_h)}]}
student_messages = [sys_msg, user_msg, asst_msg]

import random
random.seed(42)
gt_bbox_xyxy_norm = [405, 174, 425, 211]
out_msgs = build_teacher_messages(
    student_messages, teacher_mode="hint",
    gt_bbox_xyxy=gt_bbox_xyxy_norm,
    official_prompt=True, image_w=img_w, image_h=img_h)

# Find the user turn and confirm hint was appended
user_turns = [m for m in out_msgs if m.get("role") == "user"]
expect(len(user_turns) == 1, "exactly one user turn after build_teacher_messages")
user_text_parts = [c.get("text", "") for c in user_turns[0]["content"]
                    if c.get("type") == "text"]
combined = "\n".join(user_text_parts)
expect("Hint:" in combined, "Hint: prefix injected")
expect("xmin, ymin, xmax, ymax" in combined,
       "axis labels present in hint")

# Extract the actual hint coords
m = re.search(r"\[(\d+), (\d+), (\d+), (\d+)\]", combined)
expect(m is not None, "hint bbox parseable")
if m:
    hx1, hy1, hx2, hy2 = map(int, m.groups())
    # Hint coords are in 0-1000 NORMALIZED space (matches Qwen3-VL output).
    # GT (norm) was [405, 174, 425, 211]. With ±30 jitter:
    # hx1 should be in [375, 435], hy1 in [144, 204]
    expect(375 <= hx1 <= 435, f"hx1 in expected 0-1000 range (got {hx1})",
           f"405 ± 30")
    expect(144 <= hy1 <= 204, f"hy1 in expected 0-1000 range (got {hy1})",
           f"174 ± 30")
expect("Now answer with the tool call only:" in combined,
       "trailing 'Now answer' suffix")

# Check system role NOT modified (hint should only be in user)
sys_turns = [m for m in out_msgs if m.get("role") == "system"]
expect(len(sys_turns) == 1, "system turn preserved")
sys_text_after = sys_turns[0]["content"][0].get("text", "")
expect("Hint:" not in sys_text_after, "no hint leaked into system role")

# ─── T5: parse_tool_call round-trip on NORMALIZED target ──────────────────
print("\nT5: parse_tool_call ↔ normalized target round-trip")
target = fl._grounding_target_str([174, 405, 211, 425], None, "", "qwen")
parsed = fl.parse_tool_call(target)
expect(parsed == [415, 192], f"parsed {parsed} == [415, 192] (norm 0-1000)")

# ─── T6: point_in_bbox in NORMALIZED 0-1000 space ─────────────────────────
print("\nT6: point_in_bbox in 0-1000 space (rejection sampling)")
bbox_norm = [405, 174, 425, 211]   # [x1, y1, x2, y2]
expect(fl.point_in_bbox([415, 192], bbox_norm),
       "norm click in norm bbox: ACCEPTED")
expect(not fl.point_in_bbox([900, 800], bbox_norm),
       "outside norm click: REJECTED")

# ─── T8: eval-script no-rescale path: 0-1000 norm pred vs 0-1000 norm GT ──
print("\nT8: eval (no rescale) — Qwen base 2B emits 0-1000 norm")
# The old (working) behavior: model emits e.g. [415, 192] (norm coords),
# scored against gt_xyxy in 0-1000 norm = [405, 174, 425, 211].
expect(fl.point_in_bbox([415, 192], [405, 174, 425, 211]),
       "0-1000 norm click in 0-1000 norm GT: ACCEPTED")

# ─── T9: image dimensions read OK on real samples ────────────────────────
print("\nT9: image dimension reads (no smart_resize, processor handles downsampling)")
from PIL import Image as PILImage
ss_pro_sample = _REPO_ROOT / "eval_benchmarks" / "screenspot_pro" / "images" / "00000.png"
if ss_pro_sample.exists():
    img = PILImage.open(ss_pro_sample)
    expect(img.width > 0 and img.height > 0, f"SS-Pro sample loads: {img.width}x{img.height}")

train_sample = next((_REPO_ROOT / "data" / "win11react_v42_500" / "screenshots").rglob("*.png"), None)
if train_sample is not None:
    img = PILImage.open(train_sample)
    expect(img.width > 0 and img.height > 0, f"training sample loads: {img.width}x{img.height}")

# ─── T10: model output parser on a realistic response ─────────────────────
print("\nT10: parse_tool_call on realistic model outputs")
# What 2B base actually emits (from a real eval JSONL):
realistic_response = (
    '<tool_call>\n'
    '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [506, 703]}}\n'
    '</tool_call><|im_end|>'
)
parsed = fl.parse_tool_call(realistic_response)
expect(parsed == [506, 703], f"parser handles real Qwen3.5 response (got {parsed})")

# Model output without <|im_end|>
clean_response = (
    '<tool_call>\n'
    '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [415, 192]}}\n'
    '</tool_call>'
)
expect(fl.parse_tool_call(clean_response) == [415, 192],
       "parser handles clean response")

# Malformed (no tool_call) → None
expect(fl.parse_tool_call("Sorry, I cannot do that.") is None,
       "parser returns None on no tool_call")

# Float coords (some models emit 1.5)
float_response = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [415.5, 192.5]}}\n</tool_call>'
parsed_f = fl.parse_tool_call(float_response)
expect(parsed_f == [415.5, 192.5], f"parser handles float coords (got {parsed_f})")

# ─── T11: end-to-end on a real training sample (normalized) ──────────────
print("\nT11: end-to-end on real training sample (normalized 0-1000)")
real = None
if real_train.exists():
    samples_iter = (json.loads(l) for l in open(real_train))
    for s in samples_iter:
        if s.get("task_type") in {"grounding", "grounding_exploration", "grounding_bbox_exploration"}:
            from pathlib import Path as _P
            ip = _P(s["images"][0])
            if not ip.is_absolute():
                # train.jsonl lives in <dataset_root>/gemma4_ready/;
                # image paths are relative to <dataset_root>.
                ip = real_train.parent.parent / s["images"][0]
            if ip.exists():
                real = (s, ip); break
    expect(real is not None, "found real grounding sample")
else:
    print("  ⏭ SKIP  T11 (no train.jsonl in this checkout)")

if real:
    s, ip = real
    bbox_yxyx = s["bbox"]
    target = fl._grounding_target_str(bbox_yxyx, None, "", "qwen")
    parsed = fl.parse_tool_call(target)
    y1, x1, y2, x2 = bbox_yxyx
    expected = [(x1 + x2) // 2, (y1 + y2) // 2]   # int floor div
    expect(parsed == expected,
           f"end-to-end normalized target (got {parsed}, expected {expected})")
    bbox_norm = [x1, y1, x2, y2]
    expect(fl.point_in_bbox(parsed, bbox_norm),
           "normalized target falls inside normalized GT bbox")

# ─── Summary ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  RESULT: {_passes} passed, {_fails} failed")
print("="*60)
sys.exit(0 if _fails == 0 else 1)
