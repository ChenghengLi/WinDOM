"""
Stage 5: Task Generation

Converts verified element-functionality pairs into training tasks:
- Functionality Grounding: "Locate the element that..." → (x,y) coordinates
- Functionality Captioning: "What happens when you click (x,y)?" → description
- Exploration-based tasks: Uses element discovery data for additional training pairs

Uses diverse prompt templates. Adapted from AutoGUI Section 3.5.

v2: Now also generates tasks from exploration data (periodic element discovery).
"""
import json
import random
from pathlib import Path

from webos_scrapper.core.config import TaskGeneratorConfig

# Visual dedup helpers — reuse the same perceptual-hash utilities from the
# step deduplication stage so we don't duplicate code.
try:
    from webos_scrapper.deduplication.image_dedup import (
        _load_image,
        _crop_element,
        _phash,
        _hamming,
        _IMAGEHASH_AVAILABLE,
    )
    # Only enable visual dedup when imagehash is actually installed.
    # image_dedup imports successfully even without imagehash (it guards internally),
    # but _load_image / _phash silently return None in that case — making the
    # fallback text-only dedup overly aggressive.
    _VISUAL_DEDUP_AVAILABLE = _IMAGEHASH_AVAILABLE
except Exception:
    _VISUAL_DEDUP_AVAILABLE = False

# Hamming-distance threshold for full-screenshot comparison.
# Two exploration entries for the same (role, name) element are considered
# duplicates when their FULL screenshot pHash distance is ≤ this value.
# Distance > threshold = different desktop context → keep both samples.
# pHash produces a 64-bit hash so max distance is 64.
#   ≤ 5  → near-identical frames (sub-second re-render, clock tick, cursor blink)
#   ≤ 10 → same desktop state, trivial differences  (recommended default)
#   ≤ 20 → loose — many small UI state changes still count as duplicate
EXPLORATION_CROP_SIMILARITY_THRESHOLD = 10


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────────────────────────────────────

GROUNDING_PROMPTS = [
    'In this UI screenshot, what is the position of the element corresponding to the command "{}" (with point)?',
    'In the UI, where should I click if I want to complete instruction "{}" (with point)?',
    'In this screen, how can I navigate to the section that says "{}" (with point)?',
    'For the action described as "{}", where is the corresponding icon in this UI (with point)?',
    'To execute the function "{}", which item in the UI should I select (in coordinates) (with point)?',
    'On this screen, where can I find the feature that allows me to "{}" (with point)?',
    'In the current UI, I want to {}, where should I click (with point)?',
    'In this image, I want to {}, where should I click on (with point)?',
    'On this screen, I need to {}, where do I click (with point)?',
    'On this page, what is the location of the button I need to press to follow the command "{}" (with point)?',
    'In this digital interface, to initiate "{}", where is my point of interest (with point)?',
    'When using this app, for the function "{}", where is the command located (with point)?',
    'On this web page, to perform "{}", where is the link or button I will click (with point)?',
    'In this interface snapshot, to begin "{}", what is the clicking point (with point)?',
    'In this layout, I want to {}, where is the button (with point)?',
]

GROUNDING_BBOX_PROMPTS = [
    'In this UI screenshot, what is the position of the element corresponding to the command "{}" (with bbox)?',
    'In the UI, where should I click if I want to complete instruction "{}" (with bbox)?',
    'To execute the function "{}", which item in the UI should I select (in coordinates) (with bbox)?',
    'On this screen, where can I find the feature that allows me to "{}" (with bbox)?',
    'In the current UI, I want to {}, where should I click (with bbox)?',
    'On this page, what is the location of the button I need to press to follow the command "{}" (with bbox)?',
    'In this digital interface, to initiate "{}", where is my point of interest (with bbox)?',
    'On this web page, to perform "{}", where is the link or button I will click (with bbox)?',
]

CAPTIONING_PROMPTS = [
    'What happens when you tap position {} on the screen?',
    'What happens when you click point {} on the screen?',
    'Please generate a description for the element at {}.',
    'Describe the function of the element at {} on the screen.',
    'What is the function of the element at {} on the UI?',
    'Can you explain what the user interface element at {} does?',
    'What action is triggered by interacting with the area at {}?',
    'Explain the purpose of the interactive element found at {}.',
    'What feature is accessed by selecting the location at {}?',
    'Identify and describe the component located at {}.',
    'Detail the functionality of the UI element positioned at {}.',
    'How does the element at {} contribute to the overall user experience?',
]

# ── Exploration-specific prompts (for element discovery data) ────────────────

EXPLORATION_GROUNDING_PROMPTS = [
    'Where is the "{name}" {role} on this screen (with point)?',
    'Locate the {role} element labeled "{name}" in this UI (with point)?',
    'In this desktop, where can I find the "{name}" {role} (with point)?',
    'Point to the {role} with name "{name}" on screen (with point)?',
    'Where should I click to interact with "{name}" (with point)?',
    'Find the location of the {role} "{name}" in this interface (with point)?',
]

EXPLORATION_GROUNDING_BBOX_PROMPTS = [
    'Where is the "{name}" {role} on this screen (with bbox)?',
    'Locate the {role} element labeled "{name}" in this UI (with bbox)?',
    'In this desktop, where can I find the "{name}" {role} (with bbox)?',
    'What is the bounding box of the {role} with name "{name}" on screen?',
    'Give the bbox coordinates of the "{name}" {role} in this interface?',
    'In this UI, return the bounding box of the {role} labeled "{name}"?',
]

EXPLORATION_CAPTIONING_PROMPTS = [
    'What is the {role} element at {point} used for?',
    'Describe the {role} at position {point} on screen.',
    'What can I do with the element at {point}?',
    'Explain the purpose of the UI component at {point}.',
    'What feature does the element at {point} provide?',
]

ELEMENT_IDENTIFICATION_PROMPTS = [
    'What type of element is at position {} on this screen?',
    'Identify the UI component located at {}.',
    'What role does the element at {} serve in this interface?',
    'Describe the element type and function at position {}.',
]


# ──────────────────────────────────────────────────────────────────────────────
# Coordinate Normalization
# ──────────────────────────────────────────────────────────────────────────────

def normalize_point(
    bbox: dict,
    viewport_width: int,
    viewport_height: int,
    scale: int = 999,
) -> tuple:
    """Normalize the center point of a bounding box to [0, scale] range."""
    cx = bbox["x"] + bbox["width"] / 2
    cy = bbox["y"] + bbox["height"] / 2

    nx = int(cx / viewport_width * scale)
    ny = int(cy / viewport_height * scale)

    return max(0, min(nx, scale)), max(0, min(ny, scale))


def normalize_bbox(
    bbox: dict,
    viewport_width: int,
    viewport_height: int,
    scale: int = 999,
) -> tuple:
    """Normalize bounding box coordinates to [0, scale] range. Returns (x1, y1, x2, y2).

    Clamps raw bbox to the viewport intersection first so partially
    off-screen elements produce correct visible-region coordinates.
    """
    # Clamp raw bbox to viewport bounds
    x_start = max(0, bbox["x"])
    y_start = max(0, bbox["y"])
    x_end = min(viewport_width, bbox["x"] + bbox["width"])
    y_end = min(viewport_height, bbox["y"] + bbox["height"])

    x1 = int(x_start / viewport_width * scale)
    y1 = int(y_start / viewport_height * scale)
    x2 = int(x_end / viewport_width * scale)
    y2 = int(y_end / viewport_height * scale)

    return (
        max(0, min(x1, scale)),
        max(0, min(y1, scale)),
        max(0, min(x2, scale)),
        max(0, min(y2, scale)),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Task Generator
# ──────────────────────────────────────────────────────────────────────────────

class TaskGenerator:
    """Generates grounding and captioning tasks from verified element-functionality pairs.

    v2: Now also generates tasks from exploration data (periodic element discovery).
    """

    def __init__(self, config: TaskGeneratorConfig):
        self.config = config

    def _generate_exploration_tasks(
        self,
        exploration: dict,
        step: dict,
        traj_url: str,
        traj_id: str,
        viewport_width: int,
        viewport_height: int,
        all_tasks: list,
        stats: dict,
        seen_elements: dict = None,
    ):
        """Generate training tasks from exploration data (element discovery).

        v2: Now includes deduplication and quality filtering.

        seen_elements is a dict mapping (role, name) → list[Optional[crop_hash]].
        An element is only discarded as a duplicate when its element-crop is
        visually similar (pHash hamming distance ≤ EXPLORATION_CROP_SIMILARITY_THRESHOLD)
        to a crop that was already accepted for the same (role, name) pair.
        Same button on a visually different screenshot is kept.
        """
        explored_elements = exploration.get("explored_elements", [])

        # seen_elements: dict (role_lc, name_lc) -> {"hashes": list, "annotation": str}
        # Annotation is stored from the first accepted occurrence and reused for
        # visual duplicates so the same element across many screens still gets tasks.
        if seen_elements is None:
            seen_elements = {}

        for elem in explored_elements:
            bbox = elem.get("bbox")
            if not bbox or not isinstance(bbox, dict):
                continue
            if not all(k in bbox for k in ("x", "y", "width", "height")):
                continue

            role = elem.get("role", "")
            name = elem.get("name", "").strip()
            description = elem.get("description", "").strip()
            annotation = elem.get("annotation", "").strip()

            # ── QUALITY FILTERS ──────────────────────────────────────

            # Skip elements with empty or very short names
            if not name or len(name) < 2:
                stats["exploration_skipped_no_name"] = stats.get("exploration_skipped_no_name", 0) + 1
                continue

            # Skip generic/unhelpful element names
            generic_names = {
                "", "button", "link", "text", "div", "span", "input",
                "undefined", "null", "none", "unknown", "element",
            }
            if name.lower() in generic_names:
                stats["exploration_skipped_generic"] = stats.get("exploration_skipped_generic", 0) + 1
                continue

            # Skip elements that are just numbers or single characters
            if name.isdigit() or (len(name) == 1 and not name.isalpha()):
                stats["exploration_skipped_invalid"] = stats.get("exploration_skipped_invalid", 0) + 1
                continue

            # ── VISUAL DEDUPLICATION ─────────────────────────────────
            # Group elements by (role, name).  Within each group we keep an
            # element only when its screenshot crop is visually distinct from
            # every already-accepted crop for that group.  This way the same
            # button appearing on 100 different screens (menus open/closed,
            # different wallpaper, …) produces 100 training samples, while
            # an exact visual duplicate (re-rendered same frame) is dropped.

            elem_key = (role.lower(), name.lower())
            img_path = elem.get("pre_screenshot") or step.get("pre_screenshot", "")

            # Compute full-screenshot hash for this occurrence.
            # We compare FULL screenshots rather than element crops because the
            # user wants to keep the same button when it appears in a different
            # visual context (different windows open, different desktop state).
            # Crop comparison would always call "Public" a duplicate since the
            # icon pixels are identical regardless of context; full-screen
            # comparison correctly distinguishes different desktop states.
            screen_hash = None
            if _VISUAL_DEDUP_AVAILABLE and img_path:
                try:
                    img = _load_image(img_path)
                    if img:
                        screen_hash = _phash(img)
                except Exception:
                    screen_hash = None

            if elem_key in seen_elements:
                entry = seen_elements[elem_key]
                existing_hashes = entry["hashes"]

                if screen_hash is not None:
                    is_visual_dup = any(
                        h is not None
                        and _hamming(screen_hash, h) <= EXPLORATION_CROP_SIMILARITY_THRESHOLD
                        for h in existing_hashes
                    )
                    if is_visual_dup:
                        # Visual duplicate — reuse the stored annotation from the
                        # first occurrence and still generate a task (variety).
                        annotation = annotation or entry["annotation"]
                        stats["exploration_reused_annotation"] = stats.get("exploration_reused_annotation", 0) + 1
                    else:
                        # Different context — accept and register hash
                        existing_hashes.append(screen_hash)
                        if not entry["annotation"] and annotation:
                            entry["annotation"] = annotation
                else:
                    # No hash available — reuse annotation, always generate task
                    annotation = annotation or entry["annotation"]
                    stats["exploration_reused_annotation"] = stats.get("exploration_reused_annotation", 0) + 1
            else:
                # First time we see this (role, name) — always accept, store annotation
                seen_elements[elem_key] = {"hashes": [screen_hash], "annotation": annotation}

            # Use annotation if available, else description, else name
            functionality = annotation or description or name
            if not functionality:
                continue

            # Calculate normalized coordinates
            point = normalize_point(
                bbox, viewport_width, viewport_height,
                self.config.coord_scale,
            )
            norm_bbox = normalize_bbox(
                bbox, viewport_width, viewport_height,
                self.config.coord_scale,
            )

            point_str = f"({point[0]},{point[1]})"
            bbox_str = f"({norm_bbox[0]},{norm_bbox[1]},{norm_bbox[2]},{norm_bbox[3]})"

            # Use exploration screenshot if available
            image_path = elem.get("pre_screenshot") or step.get("pre_screenshot", "")

            base_sample = {
                "image": image_path,
                "func": functionality,
                "point": list(point),
                "bbox": list(norm_bbox),
                "unnormalized_box": [
                    bbox["x"], bbox["y"],
                    bbox["x"] + bbox["width"],
                    bbox["y"] + bbox["height"],
                ],
                "elem_text": name,
                "elem_tag": role,
                "device": "desktop_web_os",
                "platform": "win11react",
                "url": traj_url,
                "trajectory_id": traj_id,
                "step_index": step.get("step_index", 0),
                "source": "exploration",
            }

            # ── Exploration grounding task (point) ────────────────
            if self.config.include_grounding and name:
                prompt = random.choice(EXPLORATION_GROUNDING_PROMPTS)
                grounding_task = {
                    **base_sample,
                    "task_type": "grounding_exploration",
                    "conversations": [
                        {"role": "user", "content": prompt.format(name=name, role=role)},
                        {"role": "assistant", "content": point_str},
                    ],
                }
                all_tasks.append(grounding_task)
                stats["exploration_grounding_tasks"] = stats.get("exploration_grounding_tasks", 0) + 1

            # ── Exploration grounding task (bbox) ─────────────────
            if self.config.include_grounding and name:
                bbox_prompt = random.choice(EXPLORATION_GROUNDING_BBOX_PROMPTS)
                bbox_grounding_task = {
                    **base_sample,
                    "task_type": "grounding_bbox_exploration",
                    "conversations": [
                        {"role": "user", "content": bbox_prompt.format(name=name, role=role)},
                        {"role": "assistant", "content": bbox_str},
                    ],
                }
                all_tasks.append(bbox_grounding_task)
                stats["exploration_grounding_bbox_tasks"] = stats.get("exploration_grounding_bbox_tasks", 0) + 1

            # ── Exploration captioning task ────────────────────────
            if self.config.include_captioning:
                prompt = random.choice(EXPLORATION_CAPTIONING_PROMPTS)
                captioning_task = {
                    **base_sample,
                    "task_type": "captioning_exploration",
                    "conversations": [
                        {"role": "user", "content": prompt.format(role=role, point=point_str)},
                        {"role": "assistant", "content": functionality},
                    ],
                }
                all_tasks.append(captioning_task)
                stats["exploration_captioning_tasks"] = stats.get("exploration_captioning_tasks", 0) + 1

            # ── Element identification task ────────────────────────
            if role and name:
                prompt = random.choice(ELEMENT_IDENTIFICATION_PROMPTS)
                ident_task = {
                    **base_sample,
                    "task_type": "element_identification",
                    "conversations": [
                        {"role": "user", "content": prompt.format(point_str)},
                        {"role": "assistant", "content": f"{role}: {name}"},
                    ],
                }
                all_tasks.append(ident_task)
                stats["element_identification_tasks"] = stats.get("element_identification_tasks", 0) + 1

    def generate_tasks(
        self,
        trajectories: list,
        viewport_width: int,
        viewport_height: int,
        output_dir: str,
        preserved_explorations: list = None,
    ) -> dict:
        """
        Generate AutoGUI-style training tasks from trajectories.

        Works with BOTH annotated/verified trajectories AND raw trajectories:
        - If LLM annotation ran: uses `annotation` field and requires `verified=True`
        - If skipped: uses `action_description` as functionality text directly

        Generates 3 task types per valid step:
        1. Grounding (point): "Locate the element that..." → (x,y)
        2. Grounding (bbox): "Locate the element that..." → (x1,y1,x2,y2)
        3. Captioning: "What happens at (x,y)?" → description

        Returns summary statistics.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        all_tasks = []
        stats = {
            "total_steps": 0,
            "usable_steps": 0,
            "skipped_no_bbox": 0,
            "skipped_no_description": 0,
            "grounding_tasks": 0,
            "grounding_bbox_tasks": 0,
            "captioning_tasks": 0,
            "exploration_grounding_bbox_tasks": 0,
        }

        for traj in trajectories:
            traj_url = traj.get("url", "")
            traj_id = traj.get("trajectory_id", "")

            # Use per-trajectory viewport (supports randomized viewports)
            traj_vp = traj.get("viewport", {})
            traj_vp_w = traj_vp.get("width", viewport_width)
            traj_vp_h = traj_vp.get("height", viewport_height)

            for step in traj.get("steps", []):
                stats["total_steps"] += 1

                # Skip rejected steps
                if step.get("rejected", False):
                    stats["skipped_rejected"] = stats.get("skipped_rejected", 0) + 1
                    continue

                # Skip unverified steps (when LLM annotation was used)
                if step.get("annotation") and not step.get("verified", False):
                    stats["skipped_unverified"] = stats.get("skipped_unverified", 0) + 1
                    continue

                element = step.get("interacted_element", {})
                bbox = element.get("bbox")

                # Get functionality text: prefer LLM annotation, fallback to action_description
                functionality = (
                    step.get("annotation")
                    or step.get("action_description")
                    or element.get("description")
                    or ""
                ).strip()

                # Skip steps without bbox (keyboard actions, etc.)
                if not bbox or not isinstance(bbox, dict):
                    stats["skipped_no_bbox"] += 1
                    continue

                # Skip steps without description
                if not functionality:
                    stats["skipped_no_description"] += 1
                    continue

                # Validate bbox has required keys
                if not all(k in bbox for k in ("x", "y", "width", "height")):
                    stats["skipped_no_bbox"] += 1
                    continue

                # Skip elements whose center is off-screen
                cx = bbox["x"] + bbox["width"] / 2
                cy = bbox["y"] + bbox["height"] / 2
                if cx < 0 or cy < 0 or cx > traj_vp_w or cy > traj_vp_h:
                    stats["skipped_no_bbox"] += 1
                    continue

                stats["usable_steps"] += 1

                # Calculate normalized coordinates using per-trajectory viewport
                point = normalize_point(
                    bbox, traj_vp_w, traj_vp_h,
                    self.config.coord_scale,
                )
                norm_bbox = normalize_bbox(
                    bbox, traj_vp_w, traj_vp_h,
                    self.config.coord_scale,
                )

                point_str = f"({point[0]},{point[1]})"
                bbox_str = (
                    f"({norm_bbox[0]},{norm_bbox[1]},"
                    f"{norm_bbox[2]},{norm_bbox[3]})"
                )

                # Build base sample (AutoGUI format)
                base_sample = {
                    "image": step.get("pre_screenshot", ""),
                    "func": functionality,
                    "point": list(point),
                    "bbox": list(norm_bbox),
                    "unnormalized_box": [
                        bbox["x"], bbox["y"],
                        bbox["x"] + bbox["width"],
                        bbox["y"] + bbox["height"],
                    ],
                    "elem_text": element.get("name", ""),
                    "elem_tag": element.get("role", ""),
                    "device": "desktop_web_os",
                    "platform": "win11react",
                    "url": traj_url,
                    "trajectory_id": traj_id,
                    "step_index": step.get("step_index", 0),
                    "action_type": step.get("action_type", "click"),
                }

                # ── Grounding task (point) ───────────────────────────
                if self.config.include_grounding:
                    prompt = random.choice(GROUNDING_PROMPTS)
                    grounding_task = {
                        **base_sample,
                        "task_type": "grounding",
                        "conversations": [
                            {"role": "user", "content": prompt.format(functionality)},
                            {"role": "assistant", "content": point_str},
                        ],
                    }
                    all_tasks.append(grounding_task)
                    stats["grounding_tasks"] += 1

                    # Also generate bbox variant
                    bbox_prompt = random.choice(GROUNDING_BBOX_PROMPTS)
                    bbox_task = {
                        **base_sample,
                        "task_type": "grounding_bbox",
                        "conversations": [
                            {"role": "user", "content": bbox_prompt.format(functionality)},
                            {"role": "assistant", "content": bbox_str},
                        ],
                    }
                    all_tasks.append(bbox_task)
                    stats["grounding_bbox_tasks"] += 1

                # ── Captioning task ──────────────────────────────────
                if self.config.include_captioning:
                    prompt = random.choice(CAPTIONING_PROMPTS)
                    captioning_task = {
                        **base_sample,
                        "task_type": "captioning",
                        "conversations": [
                            {"role": "user", "content": prompt.format(point_str)},
                            {"role": "assistant", "content": functionality},
                        ],
                    }
                    all_tasks.append(captioning_task)
                    stats["captioning_tasks"] += 1

        # ── Process ALL exploration data with deduplication ──────────
        # When visual dedup (imagehash) IS available: share seen_elements globally
        # so the same element in an identical visual context is deduped across trajs.
        # When imagehash is NOT installed: reset per-trajectory so we keep one
        # sample per (role, name) per trajectory — preserving data variety without
        # requiring imagehash to be installed.
        global_seen = {} if _VISUAL_DEDUP_AVAILABLE else None

        # First process inline explorations (from non-deduplicated steps)
        for traj in trajectories:
            traj_url = traj.get("url", "")
            traj_id  = traj.get("trajectory_id", "")
            traj_seen = global_seen if global_seen is not None else {}
            for step in traj.get("steps", []):
                exploration = step.get("exploration")
                if exploration:
                    self._generate_exploration_tasks(
                        exploration=exploration,
                        step=step,
                        traj_url=traj_url,
                        traj_id=traj_id,
                        viewport_width=viewport_width,
                        viewport_height=viewport_height,
                        all_tasks=all_tasks,
                        stats=stats,
                        seen_elements=traj_seen,
                    )

        # Then process preserved explorations (from deduplicated steps),
        # grouped by trajectory so per-traj scope is respected.
        if preserved_explorations:
            from collections import defaultdict
            by_traj: dict = defaultdict(list)
            for exp_data in preserved_explorations:
                by_traj[exp_data["traj_id"]].append(exp_data)

            for traj_id, exps in by_traj.items():
                traj_seen = global_seen if global_seen is not None else {}
                for exp_data in exps:
                    self._generate_exploration_tasks(
                        exploration=exp_data["exploration"],
                        step=exp_data["step"],
                        traj_url=exp_data["traj_url"],
                        traj_id=exp_data["traj_id"],
                        viewport_width=viewport_width,
                        viewport_height=viewport_height,
                        all_tasks=all_tasks,
                        stats=stats,
                        seen_elements=traj_seen,
                    )

        # Save tasks
        tasks_file = output_path / "training_tasks.json"
        with open(tasks_file, "w") as f:
            json.dump(all_tasks, f, indent=2)

        # Save stats
        stats_file = output_path / "generation_stats.json"
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)

        return stats, all_tasks
