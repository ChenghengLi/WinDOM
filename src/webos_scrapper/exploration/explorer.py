"""
Element Explorer — Periodic Full-Page Element Discovery

Every N steps within a trajectory, enumerates ALL available interactive
elements and records their role, name, description, and bounding box.
Observation-only — no clicking, hovering, or pressing. The collected
data (plus the AXTree snapshot) is sent to the annotation stage.
"""
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from playwright.sync_api import Page

from webos_scrapper.core.config import TrajectoryConfig
from webos_scrapper.crawler.dom import (
    InteractableElement,
    StateSnapshot,
    capture_state,
    compute_axtree_diff,
    extract_interactable_elements,
)


@dataclass
class ExploredElement:
    """An element discovered during exploration with pre/post states."""
    role: str
    name: str
    description: str
    bbox: Optional[dict] = None
    pre_screenshot: Optional[str] = None
    post_screenshot: Optional[str] = None
    pre_axtree: Optional[str] = None
    post_axtree: Optional[str] = None
    diff_text: Optional[str] = None
    action_performed: str = ""
    annotation: str = ""  # Filled by annotator later

    def to_dict(self):
        d = {
            "role": self.role,
            "name": self.name,
            "description": self.description,
            "bbox": self.bbox,
            "action_performed": self.action_performed,
        }
        if self.pre_screenshot:
            d["pre_screenshot"] = self.pre_screenshot
        if self.post_screenshot:
            d["post_screenshot"] = self.post_screenshot
        if self.diff_text:
            d["diff_text"] = self.diff_text
        if self.annotation:
            d["annotation"] = self.annotation
        return d


@dataclass
class ExplorationReport:
    """Result of exploring all elements at a given trajectory step."""
    step_index: int
    total_elements_found: int
    elements_explored: int
    explored_elements: list  # list[ExploredElement]
    axtree_text: str = ""            # full AXTree at time of exploration
    overview_screenshot: str = ""    # single overview screenshot path
    timestamp: float = 0.0

    def to_dict(self):
        d = {
            "step_index": self.step_index,
            "total_elements_found": self.total_elements_found,
            "elements_explored": self.elements_explored,
            "explored_elements": [e.to_dict() for e in self.explored_elements],
            "timestamp": self.timestamp,
        }
        if self.axtree_text:
            d["axtree_text"] = self.axtree_text
        if self.overview_screenshot:
            d["overview_screenshot"] = self.overview_screenshot
        return d


class ElementExplorer:
    """
    Explores all available interactive elements on a page.

    Observation-only: for each element, records role, name, description,
    and bounding box. No clicking, hovering, or pressing — just labelling
    so downstream annotators can describe what each element does.
    """

    def __init__(self, config: TrajectoryConfig, viewport_width: int, viewport_height: int):
        self.config = config
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height

    def should_explore(self, step_index: int) -> bool:
        """Check if this step should trigger element exploration."""
        return (step_index > 0) and (step_index % self.config.explore_interval == 0)

    def explore_page(
        self,
        page: Page,
        step_index: int,
        explore_dir: Path,
        test_interactions: bool = True,  # kept for API compat, ignored
    ) -> ExplorationReport:
        """
        Enumerate all interactive elements on the current page.

        Observation-only: locates each element and records its role, name,
        description, and bounding box. Takes a single overview screenshot
        for context but does NOT hover/click/press any element.
        """
        explore_dir.mkdir(parents=True, exist_ok=True)

        # Capture current state (one screenshot + AXTree) to find elements
        overview_path = str(explore_dir / f"explore_{step_index:02d}_overview.png")
        current_state = capture_state(page, overview_path)

        all_elements = current_state.interactable_elements
        total_found = len(all_elements)

        # Filter to named elements and limit count
        named = [e for e in all_elements if e.name.strip()]
        unnamed = [e for e in all_elements if not e.name.strip()]

        # Prioritize named elements, add some unnamed
        candidates = named[:self.config.max_explore_elements]
        remaining_slots = self.config.max_explore_elements - len(candidates)
        if remaining_slots > 0 and unnamed:
            candidates.extend(unnamed[:remaining_slots])

        explored = []
        print(f"    🔍 Exploring {len(candidates)} of {total_found} elements...")

        for elem_idx, element in enumerate(candidates):
            try:
                explored_elem = self._explore_element(
                    page, element, step_index, elem_idx, explore_dir
                )
                explored.append(explored_elem)
            except Exception as e:
                print(f"    ⚠ Failed to explore [{element.role}] \"{element.name}\": {e}")
                explored.append(ExploredElement(
                    role=element.role,
                    name=element.name,
                    description=element.description,
                    action_performed=f"error: {e}",
                ))

        return ExplorationReport(
            step_index=step_index,
            total_elements_found=total_found,
            elements_explored=len(explored),
            explored_elements=explored,
            axtree_text=current_state.axtree_text,
            overview_screenshot=overview_path,
            timestamp=time.time(),
        )

    def _explore_element(
        self,
        page: Page,
        element: InteractableElement,
        step_index: int,
        elem_idx: int,
        explore_dir: Path,
    ) -> ExploredElement:
        """Record element info (role, name, bbox) without any interaction.

        Exploration is observation-only: we locate the element, read its
        bounding box, and record its accessibility metadata. No clicking,
        hovering, or pressing — just labelling for downstream annotation.
        """

        # Try to find the element with a locator
        locator = self._find_element(page, element)

        if locator is None:
            return ExploredElement(
                role=element.role,
                name=element.name,
                description=element.description,
                action_performed="not found",
            )

        bbox = locator.bounding_box()
        bbox_dict = None
        if bbox:
            # Skip elements that are off-screen
            bx, by = bbox["x"], bbox["y"]
            bw, bh = bbox["width"], bbox["height"]
            if (bx + bw < 0 or by + bh < 0
                    or bx > self.viewport_width or by > self.viewport_height):
                return ExploredElement(
                    role=element.role,
                    name=element.name,
                    description=element.description,
                    action_performed="off-screen",
                )
            bbox_dict = {
                "x": bbox["x"], "y": bbox["y"],
                "width": bbox["width"], "height": bbox["height"],
            }

        return ExploredElement(
            role=element.role,
            name=element.name,
            description=element.description,
            bbox=bbox_dict,
            action_performed="observed",
        )

    def _find_element(self, page: Page, element: InteractableElement):
        """Find an element using multiple locator strategies.

        Searches in main page first, then in all iframes.
        """
        name = element.name
        role = element.role

        # Try main page first
        result = self._find_in_frame(page, role, name)
        if result:
            return result

        # Try each iframe
        for frame in page.frames:
            if frame == page.main_frame:
                continue
            try:
                result = self._find_in_frame(frame, role, name)
                if result:
                    return result
            except Exception:
                continue

        return None

    def _find_in_frame(self, frame, role: str, name: str):
        """Find element within a specific frame using multiple strategies."""
        # Strategy 1: By role + name
        if name and role:
            try:
                loc = frame.get_by_role(role, name=name, exact=False)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                pass

        # Strategy 2: By text
        if name:
            try:
                loc = frame.get_by_text(name, exact=True)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                pass

        # Strategy 3: By aria-label
        if name:
            try:
                esc_name = name.replace('"', '\\"')
                loc = frame.locator(f'[aria-label="{esc_name}"]')
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                pass

        # Strategy 4: By title
        if name:
            try:
                esc_name = name.replace('"', '\\"')
                loc = frame.locator(f'[title="{esc_name}"]')
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                pass

        return None

    def explore_all_elements_summary(
        self, page: Page, output_path: str
    ) -> dict:
        """
        Quick enumeration of all interactive elements without interaction testing.
        Returns a summary dictionary saved to output_path.
        """
        overview_path = output_path.replace(".json", "_overview.png")
        current_state = capture_state(page, overview_path)

        elements_summary = []
        for elem in current_state.interactable_elements:
            elements_summary.append({
                "role": elem.role,
                "name": elem.name,
                "description": elem.description,
                "node_path": elem.node_path,
            })

        summary = {
            "url": page.url,
            "total_interactable_elements": len(elements_summary),
            "elements": elements_summary,
            "timestamp": time.time(),
        }

        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)

        return summary
