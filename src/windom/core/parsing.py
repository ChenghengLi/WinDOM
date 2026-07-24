"""Tool-call parsing and training-target formatting (computer_use schema)."""
from __future__ import annotations

import json as _json
import re as _re

GROUNDING_TYPES = {
    "grounding", "grounding_exploration",
    "grounding_bbox", "grounding_bbox_exploration",
}


def _to_structured_content(messages: list) -> list:
    """Convert '<image>\\ntext' string content → Qwen structured format.

    Qwen's processor also accepts the structured list-of-parts form, which
    lets us mix image placeholders with text cleanly. For plain text turns we
    still pass a list wrapping a single {type:text} dict so the chat template
    is consistent across the dataset.
    """
    out = []
    for m in messages:
        content = m.get("content")
        role = m.get("role", "user")
        if isinstance(content, str) and "<image>" in content:
            text = content.replace("<image>", "").lstrip("\n").strip()
            parts = [{"type": "image"}]
            if text:
                parts.append({"type": "text", "text": text})
            out.append({"role": role, "content": parts})
        elif isinstance(content, str):
            out.append({"role": role,
                        "content": [{"type": "text", "text": content}]})
        else:
            out.append(m)
    return out


def _grounding_target_str_pixel(bbox_yxyx, screen_w: int, screen_h: int) -> str | None:
    """Build the official-format tool call target with PIXEL coordinates.
    bbox_yxyx is stored as [y1, x1, y2, x2] in 0-1000 normalized units."""
    if not bbox_yxyx or len(bbox_yxyx) != 4 or any(v < 0 for v in bbox_yxyx):
        return None
    y1, x1, y2, x2 = bbox_yxyx
    cx_norm = (x1 + x2) / 2.0
    cy_norm = (y1 + y2) / 2.0
    cx_px = int(round(cx_norm * screen_w / 1000.0))
    cy_px = int(round(cy_norm * screen_h / 1000.0))
    return (
        '<tool_call>\n'
        f'{{"name": "computer_use", "arguments": {{"action": "left_click", '
        f'"coordinate": [{cx_px}, {cy_px}]}}}}\n'
        '</tool_call>'
    )


_TOOL_CALL_RE = _re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', _re.DOTALL)


def parse_tool_call(response: str):
    """Parse <tool_call>...</tool_call> and return [x, y] in [0, 1000], or None."""
    m = _TOOL_CALL_RE.search(response)
    if not m:
        return None
    try:
        obj = _json.loads(m.group(1))
        coord = obj['arguments']['coordinate']
        if len(coord) == 2:
            return [float(coord[0]), float(coord[1])]
        elif len(coord) == 4:
            return [(coord[0] + coord[2]) / 2.0, (coord[1] + coord[3]) / 2.0]
    except Exception:
        return None


def _grounding_target_str(bbox, point, instruction: str,
                          family: str = "qwen") -> str | None:
    """Training target: computer_use tool call with center-point click.

    bbox is stored as [y1, x1, y2, x2] (set by script 04's y,x swap).
    Output format:
        <tool_call>
        {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [cx, cy]}}
        </tool_call>
    """
    if not bbox or len(bbox) != 4 or any(v < 0 for v in bbox):
        return None
    y1, x1, y2, x2 = (int(round(v)) for v in bbox)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return (
        '<tool_call>\n'
        f'{{"name": "computer_use", "arguments": {{"action": "left_click", "coordinate": [{cx}, {cy}]}}}}\n'
        '</tool_call>'
    )
