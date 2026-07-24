"""Core shared library for WinDOM training and evaluation.

Single source of truth for the shared training/eval helpers. Call sites use
plain imports, e.g. `from windom.core import build_dataset, parse_tool_call`.

Layout:
    prompts.py   — system prompts (student + official SS-Pro evaluator)
    parsing.py   — tool-call parsing and training-target formatting
    scoring.py   — point_in_bbox
    data.py      — JSONL loading + build_dataset
    misc.py      — init_wandb
"""

from windom.core.prompts import (
    GROUNDING_SYSTEM_PROMPT_QWEN,
    OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE,
    grounding_system_prompt,
    model_family,
)
from windom.core.parsing import (
    GROUNDING_TYPES,
    _grounding_target_str,
    _grounding_target_str_pixel,
    _to_structured_content,
    parse_tool_call,
)
from windom.core.scoring import point_in_bbox
from windom.core.data import build_dataset, load_jsonl, validate_sample
from windom.core.misc import WANDB_AVAILABLE, init_wandb

__all__ = [
    "GROUNDING_SYSTEM_PROMPT_QWEN",
    "OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE",
    "grounding_system_prompt",
    "model_family",
    "GROUNDING_TYPES",
    "_grounding_target_str",
    "_grounding_target_str_pixel",
    "_to_structured_content",
    "parse_tool_call",
    "point_in_bbox",
    "build_dataset",
    "load_jsonl",
    "validate_sample",
    "WANDB_AVAILABLE",
    "init_wandb",
]
