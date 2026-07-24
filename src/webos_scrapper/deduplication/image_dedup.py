"""
Image-Based Step Deduplication
===============================
Compares trajectory steps using perceptual hashing of screenshots so that
the same button appearing on a slightly different background (different
trajectory, different wallpaper state, slightly shifted window) is still
detected as a duplicate.

Strategy (two-layer check):
  1. Element-crop hash  — crop the bounding box of the interacted element
     from the pre-screenshot and hash it.  Two steps with the same role AND
     whose element crops are visually similar → duplicate (same button).
  2. Full-screen hash   — if the element crop hash matches AND the full
     pre-screenshot is also similar → stronger duplicate signal.

The label of the FIRST seen step is shared with all its duplicates.

Efficiency tricks:
  - Perceptual hash (pHash, 8×8 DCT) via imagehash — O(1) per image
  - Hamming distance comparison against a running index — O(N) per step
  - Index is a list of (hash, step_key) so we scan only once per step
  - Large screenshots are resized to 128×128 before hashing (fast + robust)
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import imagehash
    from PIL import Image
    _IMAGEHASH_AVAILABLE = True
except ImportError:
    _IMAGEHASH_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageDedupConfig:
    """Tuning parameters for image-based deduplication."""

    # Maximum hamming distance for element-crop hashes to call a match.
    # pHash produces a 64-bit hash → max distance = 64.
    # 8  = very similar (same element, maybe 1-2 pixel shift)
    # 12 = similar (same icon, slight rendering diff)
    # 18 = loose (same widget type, may differ)
    element_hash_threshold: int = 10

    # Maximum hamming distance for full-screen hashes.
    # Used as a secondary guard: if crops match but screens are wildly different
    # we still keep the step (different context = different sample).
    screen_hash_threshold: int = 20

    # Require same (action_type, role) in addition to image similarity.
    require_same_action_role: bool = True

    # Hash size — larger = more discriminating, slower
    # 8 → 64-bit hash (recommended)
    hash_size: int = 8

    # Padding (px) to add around element bounding box crop
    bbox_padding: int = 8

    # Minimum element crop dimensions (smaller elements are skipped for crop hash)
    min_crop_width: int = 10
    min_crop_height: int = 10

    # When True (default), reset the seen-steps index between trajectories so
    # that deduplication only removes repeated steps WITHIN the same trajectory.
    # Cross-trajectory steps (same button, different trajectory) are kept as
    # separate training samples.
    # Set to False to deduplicate globally across all trajectories (old behavior,
    # but this was too aggressive — 1756 steps → 28 for 55 scripted trajectories).
    per_trajectory: bool = True


# ──────────────────────────────────────────────────────────────────────────────
# Hashing helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_image(path: str) -> Optional["Image.Image"]:
    """Load image, return None on failure."""
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def _phash(img: "Image.Image", hash_size: int = 8) -> Optional["imagehash.ImageHash"]:
    """Compute perceptual hash of an image."""
    try:
        return imagehash.phash(img, hash_size=hash_size)
    except Exception:
        return None


def _crop_element(img: "Image.Image", bbox: dict, padding: int = 8) -> Optional["Image.Image"]:
    """
    Crop the element region from a screenshot.

    bbox dict has keys: x, y, width, height (all floats, screen coords).
    """
    try:
        x = int(bbox.get("x", 0))
        y = int(bbox.get("y", 0))
        w = int(bbox.get("width", 0))
        h = int(bbox.get("height", 0))

        if w <= 0 or h <= 0:
            return None

        iw, ih = img.size
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(iw, x + w + padding)
        y2 = min(ih, y + h + padding)

        if x2 <= x1 or y2 <= y1:
            return None

        return img.crop((x1, y1, x2, y2))
    except Exception:
        return None


def _hamming(a, b) -> int:
    """Hamming distance between two imagehash.ImageHash objects."""
    return a - b  # imagehash overloads __sub__ as hamming distance


# ──────────────────────────────────────────────────────────────────────────────
# Main deduplicator
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class _IndexEntry:
    """One entry in the seen-steps index."""
    action_type: str
    role: str
    name: str
    screen_hash: Optional[object]   # imagehash.ImageHash or None
    crop_hash: Optional[object]     # imagehash.ImageHash or None
    axtree_sig: Optional[str]       # first 200 chars of pre_axtree
    label: Optional[str]            # annotation label (filled after annotation)


class ImageDeduplicator:
    """
    Deduplicate trajectory steps using screenshot perceptual hashing.

    Usage:
        dedup = ImageDeduplicator(config, screenshots_dir)
        unique_steps, stats = dedup.deduplicate(trajectories)
    """

    def __init__(self, config: ImageDedupConfig, screenshots_dir: str):
        self.config = config
        self.screenshots_dir = Path(screenshots_dir)
        self._index: list[_IndexEntry] = []

        if not _IMAGEHASH_AVAILABLE:
            print("  ⚠ imagehash not available — falling back to text-only dedup")

    # ── Public API ────────────────────────────────────────────────────────

    def deduplicate(self, trajectories: list[dict]) -> tuple[list[dict], dict]:
        """
        Run deduplication on all trajectories in-place.

        Returns:
            (trajectories, stats_dict)
        """
        stats = {
            "total_before": 0,
            "dup_interaction_text": 0,   # same (action, role, name) + similar screen
            "dup_element_crop": 0,        # same element region in different context
            "dup_axtree": 0,              # identical AXTree signature (fast path)
            "kept": 0,
        }

        for traj in trajectories:
            # Per-trajectory mode: reset the index so we only deduplicate
            # repeated steps WITHIN the same trajectory, not across trajectories.
            # This preserves cross-trajectory diversity (same button on different
            # desktop states in different trajectories = valid separate samples).
            if self.config.per_trajectory:
                self._index = []

            original_steps = traj.get("steps", [])
            stats["total_before"] += len(original_steps)
            kept_steps = []

            for step in original_steps:
                is_dup, dup_reason = self._is_duplicate(step, traj)
                if is_dup:
                    stats[dup_reason] = stats.get(dup_reason, 0) + 1
                else:
                    kept_steps.append(step)
                    self._add_to_index(step, traj)
                    stats["kept"] += 1

            traj["steps"] = kept_steps

        return trajectories, stats

    # ── Private: duplicate detection ──────────────────────────────────────

    def _is_duplicate(self, step: dict, traj: dict) -> tuple[bool, str]:
        """
        Check if step is a duplicate of anything already in the index.

        Returns (is_duplicate, reason_key).
        """
        elem = step.get("interacted_element", {})
        action_type = step.get("action_type", "")
        role = elem.get("role", "")
        name = (elem.get("name") or "").strip()

        # ── Fast path: AXTree signature ───────────────────────────────────
        # Use MD5(full_axtree + action_type + role + name) as the signature so
        # that only steps that interact with the EXACT SAME element in the
        # EXACT SAME desktop state are caught.
        # The old 200-char prefix was far too short: all WebOS steps share the
        # same desktop/taskbar at the start of the AXTree, causing massive
        # false-positive deduplication (1756 → 28 steps across 55 trajectories).
        axtree = step.get("pre_axtree", "")
        axtree_sig = None
        if axtree:
            sig_src = axtree + "|" + action_type + "|" + role + "|" + name
            axtree_sig = hashlib.md5(sig_src.encode("utf-8", errors="replace")).hexdigest()

        if axtree_sig:
            for entry in self._index:
                if entry.axtree_sig == axtree_sig:
                    return True, "dup_axtree"

        if not _IMAGEHASH_AVAILABLE:
            # Text-only fallback
            if name:
                for entry in self._index:
                    if (entry.action_type == action_type
                            and entry.role == role
                            and entry.name == name):
                        return True, "dup_interaction_text"
            return False, ""

        # ── Load screenshot and compute hashes ────────────────────────────
        traj_id = traj.get("trajectory_id", "")
        pre_ss = self._find_screenshot(traj_id, step, "pre")
        screen_hash = None
        crop_hash = None

        if pre_ss:
            img = _load_image(str(pre_ss))
            if img:
                screen_hash = _phash(img, self.config.hash_size)
                bbox = elem.get("bbox")
                if bbox:
                    crop = _crop_element(
                        img, bbox, self.config.bbox_padding
                    )
                    if crop and (
                        crop.width >= self.config.min_crop_width
                        and crop.height >= self.config.min_crop_height
                    ):
                        crop_hash = _phash(crop, self.config.hash_size)

        # ── Compare against index ─────────────────────────────────────────
        cfg = self.config

        for entry in self._index:
            # Check 1: same element identity + visually similar screen
            if name and entry.name == name and entry.role == role:
                if cfg.require_same_action_role and entry.action_type != action_type:
                    continue
                # If we have screen hashes for both, check visual similarity
                if screen_hash and entry.screen_hash:
                    dist = _hamming(screen_hash, entry.screen_hash)
                    if dist <= cfg.screen_hash_threshold:
                        return True, "dup_interaction_text"
                elif not screen_hash and not entry.screen_hash:
                    # Neither has a screenshot — text-only match is enough
                    return True, "dup_interaction_text"

            # Check 2: visually identical element crop (same button, different name/screen)
            if crop_hash and entry.crop_hash and entry.role == role:
                crop_dist = _hamming(crop_hash, entry.crop_hash)
                if crop_dist <= cfg.element_hash_threshold:
                    # Secondary screen guard: don't deduplicate if screens are
                    # wildly different (same icon, totally different context)
                    if screen_hash and entry.screen_hash:
                        screen_dist = _hamming(screen_hash, entry.screen_hash)
                        if screen_dist > cfg.screen_hash_threshold * 2:
                            continue  # Different context — keep as separate sample
                    return True, "dup_element_crop"

        return False, ""

    # ── Private: index management ─────────────────────────────────────────

    def _add_to_index(self, step: dict, traj: dict):
        """Add a step to the seen-steps index."""
        elem = step.get("interacted_element", {})
        action_type = step.get("action_type", "")
        role = elem.get("role", "")
        name = (elem.get("name") or "").strip()
        axtree = step.get("pre_axtree", "")
        axtree_sig = None
        if axtree:
            sig_src = axtree + "|" + action_type + "|" + role + "|" + name
            axtree_sig = hashlib.md5(sig_src.encode("utf-8", errors="replace")).hexdigest()

        screen_hash = None
        crop_hash = None

        if _IMAGEHASH_AVAILABLE:
            traj_id = traj.get("trajectory_id", "")
            pre_ss = self._find_screenshot(traj_id, step, "pre")
            if pre_ss:
                img = _load_image(str(pre_ss))
                if img:
                    screen_hash = _phash(img, self.config.hash_size)
                    bbox = elem.get("bbox")
                    if bbox:
                        crop = _crop_element(img, bbox, self.config.bbox_padding)
                        if crop and (
                            crop.width >= self.config.min_crop_width
                            and crop.height >= self.config.min_crop_height
                        ):
                            crop_hash = _phash(crop, self.config.hash_size)

        self._index.append(_IndexEntry(
            action_type=action_type,
            role=role,
            name=name,
            screen_hash=screen_hash,
            crop_hash=crop_hash,
            axtree_sig=axtree_sig,
            label=step.get("annotation"),
        ))

    # ── Private: screenshot path resolution ──────────────────────────────

    def _find_screenshot(self, traj_id: str, step: dict, which: str) -> Optional[Path]:
        """
        Locate the pre/post screenshot for a step.

        Tries multiple naming conventions:
          step_NN_pre.png / step_NN_post.png
          step_NNN_before.png / step_NNN_after.png
        """
        # Try direct path from step data first (most reliable)
        field = "pre_screenshot" if which == "pre" else "post_screenshot"
        direct = step.get(field)
        if direct:
            p = Path(direct)
            if p.exists():
                return p
            # Try relative to screenshots_dir
            p2 = self.screenshots_dir / traj_id / p.name
            if p2.exists():
                return p2

        step_idx = step.get("step_index", step.get("step_id"))
        if step_idx is None:
            return None

        traj_dir = self.screenshots_dir / traj_id
        if not traj_dir.exists():
            return None

        # Convention A: step_NN_pre.png (2-digit)
        suffix_a = "pre" if which == "pre" else "post"
        for fmt in (f"step_{step_idx:02d}_{suffix_a}.png",
                    f"step_{step_idx:03d}_{suffix_a}.png"):
            p = traj_dir / fmt
            if p.exists():
                return p

        # Convention B: step_NNN_before.png / step_NNN_after.png
        suffix_b = "before" if which == "pre" else "after"
        for fmt in (f"step_{step_idx:02d}_{suffix_b}.png",
                    f"step_{step_idx:03d}_{suffix_b}.png"):
            p = traj_dir / fmt
            if p.exists():
                return p

        return None


# ──────────────────────────────────────────────────────────────────────────────
# Convenience function for pipeline integration
# ──────────────────────────────────────────────────────────────────────────────

def deduplicate_trajectories(
    trajectories: list[dict],
    screenshots_dir: str,
    element_hash_threshold: int = 10,
    screen_hash_threshold: int = 20,
    require_same_action_role: bool = True,
    per_trajectory: bool = True,
) -> tuple[list[dict], dict]:
    """
    Deduplicate trajectory steps using image perceptual hashing.

    Args:
        trajectories:             List of trajectory dicts (modified in-place).
        screenshots_dir:          Root directory containing per-trajectory screenshot folders.
        element_hash_threshold:   Max pHash hamming distance for element-crop match (0–64).
        screen_hash_threshold:    Max pHash hamming distance for full-screen match (0–64).
        require_same_action_role: Also require same (action_type, role) for text-named matches.
        per_trajectory:           If True (default), only deduplicate within each trajectory,
                                  not across trajectories. Prevents cross-trajectory elimination
                                  which was causing 1756 → 28 step collapse with scripted data.

    Returns:
        (trajectories, stats_dict) where stats_dict has counts of removed/kept steps.
    """
    cfg = ImageDedupConfig(
        element_hash_threshold=element_hash_threshold,
        screen_hash_threshold=screen_hash_threshold,
        require_same_action_role=require_same_action_role,
        per_trajectory=per_trajectory,
    )
    deduplicator = ImageDeduplicator(cfg, screenshots_dir)
    return deduplicator.deduplicate(trajectories)
