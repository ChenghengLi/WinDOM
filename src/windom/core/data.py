"""Dataset loading and construction (JSONL → HF Dataset in chat format)."""
from __future__ import annotations

import json
from pathlib import Path

from windom.core.parsing import (
    GROUNDING_TYPES,
    _grounding_target_str,
    _to_structured_content,
)
from windom.core.prompts import (
    OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE,
    grounding_system_prompt,
)


def load_jsonl(path: Path) -> list:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def validate_sample(sample: dict) -> bool:
    messages = sample.get("messages", [])
    if len(messages) < 2:
        return False
    images = sample.get("images", [])
    if not images:
        return False
    if not Path(images[0]).exists():
        return False
    return True


def build_dataset(data_path: Path, processor, max_samples: int | None = None,
                  family: str = "qwen", official_prompt: bool = False):
    """Build a HF Dataset from JSONL, in Unsloth vision-collator format.

    Two prompt regimes, selected by `official_prompt`:

      - official_prompt=True (paper runs): prepend the official
        ScreenSpot-Pro evaluator system prompt (with the image's real
        resolution), keep only GROUNDING_TYPES samples, and emit the
        target as a `computer_use` tool call in normalized 0-1000
        coords — so the prompt at training matches the prompt at eval
        verbatim.
      - official_prompt=False: fold the grounding system prompt into
        the user turn and emit the normalized 0-1000 pointing target.

    Performance: we store image **paths** (strings) and cast the column
    to HF Datasets' `Image()` feature. PILs are decoded lazily per-batch
    by the collator instead of eagerly at build time. This drops dataset
    build from minutes → seconds on 10k+ samples.
    """
    from datasets import Dataset, Features, Sequence, Value
    from datasets import Image as HFImage
    from PIL import Image as PILImage

    samples = load_jsonl(data_path)
    if max_samples is not None:
        samples = samples[:max_samples]

    processed = []
    skipped = 0
    for s in samples:
        images = s.get("images", [])
        if not images or not Path(images[0]).exists():
            skipped += 1
            continue

        messages = _to_structured_content(s.get("messages", []))
        bbox = s.get("bbox") or [-1.0, -1.0, -1.0, -1.0]
        if len(bbox) != 4:
            bbox = [-1.0, -1.0, -1.0, -1.0]

        # Extract the user's instruction text (the non-image part of the
        # first user turn) so we can reuse it as the pointing label.
        user_text = ""
        for m in messages:
            if m.get("role") == "user":
                for c in m.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "text":
                        user_text = c.get("text", "")
                        break
                break

        task_type = s.get("task_type", "")

        if official_prompt:
            # Official-format prompt construction. Read image dims so we can
            # build the system prompt with the right resolution claim.
            # IMPORTANT: target tool call uses 0-1000 NORMALIZED coords —
            # NOT pixel coords. The Qwen3-VL family natively emits in
            # 0-1000 range, and the official ScreenSpot-Pro evaluator
            # parses by dividing model output by 1000 to get [0, 1] norm.
            # The "screen's resolution is W×H" framing in the system prompt
            # is decorative; the model ignores it for output range.
            try:
                with PILImage.open(images[0]) as _img:
                    img_w, img_h = _img.size
            except Exception:
                skipped += 1; continue

            # Normalized 0-1000 target (matches official evaluator).
            target = _grounding_target_str(bbox, s.get("point"), user_text, family)
            if not target or task_type not in GROUNDING_TYPES:
                skipped += 1; continue

            sys_text = OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE.format(
                sw=img_w, sh=img_h)
            messages = [
                {"role": "system",
                 "content": [{"type": "text", "text": sys_text}]},
                {"role": "user",
                 "content": [{"type": "image"},
                             {"type": "text", "text": user_text}]},
                {"role": "assistant",
                 "content": [{"type": "text", "text": target}]},
            ]
            row = {
                "messages":   messages,
                "images":     [str(images[0])],
                "bbox":       [float(v) for v in bbox],
                "task_type":  task_type,
                "instruction": user_text,
                "image_w":    int(img_w),
                "image_h":    int(img_h),
            }
            processed.append(row)
            continue

        # ── Non-official-prompt path: system prompt folded into user turn,
        #    normalized [0-1000] target coords. ──
        target = _grounding_target_str(bbox, s.get("point"), user_text, family)
        if target and task_type in GROUNDING_TYPES:
            messages = [m for m in messages
                        if m.get("role") not in ("model", "assistant")]
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": target}],
            })
        else:
            for mm in messages:
                if mm.get("role") == "model":
                    mm["role"] = "assistant"

        sys_prompt = grounding_system_prompt(family)
        for mm in messages:
            if mm.get("role") == "user":
                for c in mm.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "text":
                        c["text"] = f"{sys_prompt}\n\n{c.get('text','')}".strip()
                        break
                else:
                    mm["content"].append({
                        "type": "text",
                        "text": sys_prompt,
                    })
                break

        row = {
            "messages":  messages,
            "images":    [str(images[0])],
            "bbox":      [float(v) for v in bbox],
            "task_type": task_type,
        }
        processed.append(row)

    if skipped:
        print(f"    Skipped {skipped} samples (missing/bad paths)")

    if not processed:
        # Empty split (e.g. val.jsonl has no rows). Return an empty Dataset
        # with the right schema so downstream code doesn't crash.
        return Dataset.from_list([])

    ds = Dataset.from_list(processed)
    # Lazy-decode images per-access. HF Image() accepts a path string and
    # materializes PIL only when the row is indexed by the collator.
    ds = ds.cast_column("images", Sequence(HFImage()))
    return ds
