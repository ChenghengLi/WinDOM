"""
OS-Aware Web Crawler

Executes trajectory plans on OS-like web environments, capturing
pre/post screenshots and AXTrees at every interaction step.
Supports OS-specific interactions: double-click, right-click, keyboard.
"""
import json
import random
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    sync_playwright,
)
from tqdm import tqdm

from webos_scrapper.core.config import CrawlerConfig, TrajectoryConfig
from webos_scrapper.crawler.dom import (
    BROWSER_ARGS_IFRAME_ACCESS,
    InteractableElement,
    StateSnapshot,
    capture_state,
    compute_axtree_diff,
    extract_interactable_elements,
)
from webos_scrapper.core.types import TrajectoryAction, TrajectoryPlan, TrajectoryStepResult


# ──────────────────────────────────────────────────────────────────────────────
# OS-Aware Web Crawler
# ──────────────────────────────────────────────────────────────────────────────

class OSCrawler:
    """
    Interactive web crawler for OS-like environments.

    Executes pre-planned trajectories, capturing state before and after
    each interaction. Supports OS-specific interactions like double-click,
    right-click, and keyboard input.
    """

    def __init__(
        self,
        crawler_config: CrawlerConfig,
        trajectory_config: TrajectoryConfig,
        output_dir: str,
    ):
        self.crawler_config = crawler_config
        self.trajectory_config = trajectory_config
        self.output_dir = Path(output_dir)
        self.screenshots_dir = self.output_dir / "screenshots"
        self.trajectories_dir = self.output_dir / "trajectories"
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

    def execute_all_trajectories(
        self,
        url: str,
        trajectory_plans: list[TrajectoryPlan],
    ) -> list[dict]:
        """Execute all trajectory plans and save results."""
        all_results = []

        with sync_playwright() as p:
            browser_type = getattr(p, self.crawler_config.browser, p.chromium)
            browser = browser_type.launch(
                headless=self.crawler_config.headless,
                args=BROWSER_ARGS_IFRAME_ACCESS,
            )
            if self.crawler_config.browser == "firefox":
                ua = (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:122.0) "
                    "Gecko/20100101 Firefox/122.0"
                )
            else:
                ua = (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            context = browser.new_context(
                viewport={
                    "width": self.crawler_config.viewport_width,
                    "height": self.crawler_config.viewport_height,
                },
                user_agent=ua,
            )

            for plan in tqdm(trajectory_plans, desc="Executing trajectories"):
                try:
                    result = self._execute_trajectory(context, url, plan)
                    if result:
                        all_results.append(result)
                except Exception as e:
                    print(f"  ✗ Trajectory {plan.trajectory_id} failed: {e}")
                    traceback.print_exc()

            context.close()
            browser.close()

        return all_results

    def _execute_trajectory(
        self,
        context: BrowserContext,
        url: str,
        plan: TrajectoryPlan,
    ) -> Optional[dict]:
        """Execute a single trajectory plan."""
        page = context.new_page()
        page.set_default_timeout(self.crawler_config.timeout_ms)

        traj_dir = self.screenshots_dir / plan.trajectory_id
        traj_dir.mkdir(parents=True, exist_ok=True)

        steps_results = []

        try:
            print(f"\n🎬 Trajectory: {plan.name}")
            print(f"   {plan.description}")

            # Load the OS environment
            page.goto(url, wait_until="networkidle",
                       timeout=self.crawler_config.timeout_ms)
            page.wait_for_timeout(self.crawler_config.page_load_wait_ms)

            # Auto-login if credentials are configured and a login form is present
            self._maybe_login(page)

            # Execute each planned action
            for step_idx, action in enumerate(plan.actions):
                if step_idx >= self.trajectory_config.max_steps_per_trajectory:
                    break

                try:
                    result = self._execute_action(
                        page, step_idx, action, traj_dir
                    )
                    if result:
                        steps_results.append(result.to_dict())
                        print(
                            f"  ✓ Step {step_idx}: {action.action_type} "
                            f"→ {action.description}"
                        )
                    else:
                        # Fallback: try random interaction
                        result = self._execute_fallback(
                            page, step_idx, action, traj_dir
                        )
                        if result:
                            steps_results.append(result.to_dict())
                            print(
                                f"  ◐ Step {step_idx}: fallback "
                                f"→ {result.action_description}"
                            )
                        else:
                            print(
                                f"  ○ Step {step_idx}: skipped "
                                f"→ {action.description}"
                            )
                except Exception as e:
                    print(f"  ✗ Step {step_idx}: {e}")
                    continue

        except Exception as e:
            print(f"  ✗ Navigation failed: {e}")
            return None
        finally:
            page.close()

        if not steps_results:
            return None

        trajectory_data = {
            "url": url,
            "trajectory_id": plan.trajectory_id,
            "trajectory_name": plan.name,
            "trajectory_description": plan.description,
            "num_steps": len(steps_results),
            "viewport": {
                "width": self.crawler_config.viewport_width,
                "height": self.crawler_config.viewport_height,
            },
            "steps": steps_results,
        }

        # Save trajectory JSON
        traj_path = self.trajectories_dir / f"{plan.trajectory_id}.json"
        with open(traj_path, "w") as f:
            json.dump(trajectory_data, f, indent=2)

        print(f"  💾 Saved {len(steps_results)} steps → {traj_path.name}")
        return trajectory_data

    def _maybe_login(self, page: Page) -> None:
        """Log in and set up the desktop for scraping.

        Win11 React: click lock screen + sign-in button to reach desktop.
        Falls back to generic form-based login for other sites.
        """
        username = self.crawler_config.login_username
        password = self.crawler_config.login_password

        # ── Win11 React lock screen bypass ─────────────────────────────────
        try:
            lockscreen = page.locator(".lockscreen")
            if lockscreen.count() > 0 and lockscreen.first.is_visible():
                lockscreen.first.click(timeout=3000)
                page.wait_for_timeout(800)
                sign_in = page.locator(".signInBtn")
                if sign_in.count() > 0 and sign_in.first.is_visible():
                    sign_in.first.click(timeout=3000)
                    page.wait_for_timeout(2000)
        except Exception:
            pass

        # ── Generic form-based fallback ──────────────────────────────────
        if not username or not password:
            return

        username_selectors = [
            'input[name="username"]', 'input[name="user"]',
            'input[autocomplete="username"]', 'input[type="text"]',
            'input[placeholder*="username" i]', 'input[placeholder*="user" i]',
        ]
        password_selectors = [
            'input[type="password"]', 'input[name="password"]',
            'input[autocomplete="current-password"]',
        ]

        try:
            username_loc = None
            for sel in username_selectors:
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible():
                    username_loc = loc.first
                    break
            if username_loc is None:
                return

            password_loc = None
            for sel in password_selectors:
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible():
                    password_loc = loc.first
                    break
            if password_loc is None:
                return

            username_loc.fill(username)
            page.wait_for_timeout(300)
            password_loc.fill(password)
            page.wait_for_timeout(300)

            for sel in ['button[type="submit"]', 'input[type="submit"]',
                        'button:has-text("Log in")', 'button:has-text("Login")',
                        'button:has-text("Sign in")', 'button:has-text("Continue")']:
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible():
                    loc.first.click()
                    break
            else:
                password_loc.press("Enter")

            page.wait_for_timeout(self.crawler_config.page_load_wait_ms)
            print("  🔑 Auto-login completed")
        except Exception as e:
            print(f"  ⚠ Auto-login skipped: {e}")

    def _execute_action(
        self,
        page: Page,
        step_idx: int,
        action: TrajectoryAction,
        traj_dir: Path,
    ) -> Optional[TrajectoryStepResult]:
        """Execute a single planned action with pre/post state capture."""

        # 1. Capture pre-interaction state
        pre_path = str(traj_dir / f"step_{step_idx:02d}_pre.png")
        pre_state = capture_state(page, pre_path)

        # 2. Find and interact with the target element
        element, bbox = self._find_and_interact(page, action, pre_state)
        if element is None and action.action_type not in ("right_click", "type", "key", "drag"):
            return None

        # Handle special actions that don't need an element
        if action.action_type == "right_click" and element is None:
            # Right-click on empty area (center of viewport)
            cx = self.crawler_config.viewport_width // 2
            cy = self.crawler_config.viewport_height // 2
            page.mouse.click(cx, cy, button="right")
            element_dict = {
                "role": "desktop",
                "name": "Desktop Background",
                "description": "Empty desktop area",
                "bbox": {"x": cx, "y": cy, "width": 1, "height": 1},
            }
        elif action.action_type == "type":
            page.keyboard.type(action.input_text or "", delay=50)
            element_dict = {
                "role": "keyboard",
                "name": action.input_text or "",
                "description": f"Typed: {action.input_text}",
            }
        elif action.action_type == "key":
            page.keyboard.press(action.key_combo or "Enter")
            element_dict = {
                "role": "keyboard",
                "name": action.key_combo or "",
                "description": f"Pressed: {action.key_combo}",
            }
        elif action.action_type == "drag" and element is None:
            # Drag from center of viewport if no element found
            cx = self.crawler_config.viewport_width // 2
            cy = self.crawler_config.viewport_height // 3  # upper third for title bars
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + action.drag_offset_x, cy + action.drag_offset_y, steps=10)
            page.mouse.up()
            element_dict = {
                "role": "titlebar",
                "name": action.target_name or "Window",
                "description": f"Dragged by ({action.drag_offset_x}, {action.drag_offset_y})",
                "bbox": {"x": cx, "y": cy, "width": 1, "height": 1},
            }
        else:
            element_dict = element.to_dict() if hasattr(element, "to_dict") else element

        # 3. Wait for UI to settle
        page.wait_for_timeout(action.wait_ms)

        # 4. Capture post-interaction state
        post_path = str(traj_dir / f"step_{step_idx:02d}_post.png")
        post_state = capture_state(page, post_path)

        # 5. Compute diff
        diff_text, is_navigation = compute_axtree_diff(
            pre_state.axtree_text, post_state.axtree_text
        )

        return TrajectoryStepResult(
            step_index=step_idx,
            action_type=action.action_type,
            pre_screenshot=pre_path,
            pre_axtree=pre_state.axtree_text,
            interacted_element=element_dict,
            post_screenshot=post_path,
            post_axtree=post_state.axtree_text,
            action_description=action.description,
            diff_text=diff_text,
            is_navigation=is_navigation,
            timestamp=time.time(),
        )

    def _find_and_interact(
        self,
        page: Page,
        action: TrajectoryAction,
        pre_state: StateSnapshot,
    ) -> tuple[Optional[InteractableElement], Optional[dict]]:
        """Find a matching element and interact with it."""

        # Strategy 1: Match by role + name from AXTree elements
        if action.target_name:
            for elem in pre_state.interactable_elements:
                if self._element_matches(elem, action):
                    result = self._interact_with_element(
                        page, elem, action.action_type, action
                    )
                    if result:
                        bbox = result
                        elem.bbox = bbox
                        return elem, bbox

        # Strategy 2: Use Playwright locators
        if action.target_name:
            try:
                locator = self._find_by_locator(page, action)
                if locator and locator.count() > 0:
                    target = locator.first
                    if target.is_visible():
                        bbox = target.bounding_box()
                        if bbox:
                            self._perform_action(target, action.action_type, action)
                            elem = InteractableElement(
                                role=action.target_role or "unknown",
                                name=action.target_name or "",
                                description=action.target_description,
                                bbox={
                                    "x": bbox["x"], "y": bbox["y"],
                                    "width": bbox["width"],
                                    "height": bbox["height"],
                                },
                            )
                            return elem, elem.bbox
            except Exception:
                pass

        return None, None

    def _element_matches(
        self, elem: InteractableElement, action: TrajectoryAction
    ) -> bool:
        """Check if an element matches the action target criteria."""
        if action.target_name:
            target_lower = action.target_name.lower()
            elem_lower = elem.name.lower()
            name_match = (
                target_lower in elem_lower
                # Reverse match only if element name is long enough to be meaningful
                or (len(elem_lower) >= 3 and elem_lower in target_lower)
            )
            if not name_match:
                return False

        if action.target_role:
            if elem.role.lower() != action.target_role.lower():
                return False

        return True

    def _interact_with_element(
        self,
        page: Page,
        element: InteractableElement,
        action_type: str,
        action: TrajectoryAction = None,
    ) -> Optional[dict]:
        """Interact with an element on the page. Returns bbox if successful."""
        try:
            locator = None

            # Try by role + name
            if element.name:
                try:
                    loc = page.get_by_role(element.role, name=element.name, exact=False)
                    if loc.count() > 0 and loc.first.is_visible():
                        locator = loc.first
                except Exception:
                    pass

            # Try by text
            if locator is None and element.name:
                try:
                    loc = page.get_by_text(element.name, exact=True)
                    if loc.count() > 0 and loc.first.is_visible():
                        locator = loc.first
                except Exception:
                    pass

            # Try by aria-label
            if locator is None and element.name:
                try:
                    esc_name = element.name.replace('"', '\\"')
                    loc = page.locator(f'[aria-label="{esc_name}"]')
                    if loc.count() > 0 and loc.first.is_visible():
                        locator = loc.first
                except Exception:
                    pass

            # Try by title attribute
            if locator is None and element.name:
                try:
                    esc_name = element.name.replace('"', '\\"')
                    loc = page.locator(f'[title="{esc_name}"]')
                    if loc.count() > 0 and loc.first.is_visible():
                        locator = loc.first
                except Exception:
                    pass

            if locator is None:
                return None

            bbox = locator.bounding_box()
            if not bbox:
                return None

            bbox_dict = {
                "x": bbox["x"], "y": bbox["y"],
                "width": bbox["width"], "height": bbox["height"],
            }

            # Check within viewport — skip off-screen elements instead of
            # scrolling, since OS-like UIs (Win11) are fixed-layout
            # desktops that should never scroll. Scrolling causes viewport
            # shifts and gaps in the captured screenshots.
            vw = self.crawler_config.viewport_width
            vh = self.crawler_config.viewport_height
            if not (0 <= bbox["x"] and 0 <= bbox["y"]
                    and bbox["x"] + bbox["width"] <= vw + 50
                    and bbox["y"] + bbox["height"] <= vh + 50):
                return None

            self._perform_action(locator, action_type, action)
            return bbox_dict

        except Exception:
            return None

    def _find_by_locator(self, page: Page, action: TrajectoryAction):
        """Find element by Playwright locator strategies.

        Searches in main page first, then in all iframes.
        """
        name = action.target_name
        role = action.target_role

        # Try main page first
        loc = self._find_in_frame(page, role, name)
        if loc:
            return loc

        # Try each iframe
        for frame in page.frames:
            if frame == page.main_frame:
                continue
            try:
                loc = self._find_in_frame(frame, role, name)
                if loc:
                    return loc
            except Exception:
                continue

        return None

    def _find_in_frame(self, frame, role: str, name: str):
        """Find a visible element within a specific frame."""
        if role and name:
            try:
                loc = frame.get_by_role(role, name=name, exact=False)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc
            except Exception:
                pass

        if name:
            try:
                loc = frame.get_by_text(name, exact=False)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc
            except Exception:
                pass

            try:
                esc_name = name.replace('"', '\\"')
                loc = frame.locator(f'[aria-label="{esc_name}"]')
                if loc.count() > 0 and loc.first.is_visible():
                    return loc
            except Exception:
                pass

            try:
                esc_name = name.replace('"', '\\"')
                loc = frame.locator(f'[title="{esc_name}"]')
                if loc.count() > 0 and loc.first.is_visible():
                    return loc
            except Exception:
                pass

        return None

    def _perform_action(self, locator, action_type: str, action=None):
        """Perform the specified action on a locator."""
        if action_type == "double_click":
            locator.dblclick(timeout=5000)
        elif action_type == "right_click":
            locator.click(button="right", timeout=5000)
        elif action_type == "hover":
            locator.hover(timeout=5000)
        elif action_type == "drag":
            # Drag the element by offset
            bbox = locator.bounding_box()
            if bbox and action:
                cx = bbox["x"] + bbox["width"] / 2
                cy = bbox["y"] + bbox["height"] / 2
                locator.hover(timeout=5000)
                from playwright.sync_api import Page
                page = locator.page
                page.mouse.down()
                page.mouse.move(
                    cx + action.drag_offset_x,
                    cy + action.drag_offset_y,
                    steps=10,
                )
                page.mouse.up()
            else:
                locator.click(timeout=5000)
        else:  # click
            locator.click(timeout=5000)

    # Elements to avoid in fallback (games, entertainment, non-productive)
    _FALLBACK_BLOCKLIST = {
        "doom", "spacecadet", "pinball", "boxedwine", "quake",
        "game", "play", "irc",
    }
    # Preferred productive elements for fallback (scored higher)
    _FALLBACK_PREFERRED_ROLES = {"button", "menuitem", "listitem", "textbox"}
    _FALLBACK_PREFERRED_NAMES = {
        "start", "maximize", "minimize", "close", "back", "forward",
        "my pc", "file explorer", "browser", "monaco editor", "terminal",
        "users", "public", "documents", "downloads", "desktop",
    }

    def _fallback_score(self, elem: InteractableElement) -> int:
        """Score an element for fallback priority (higher = better)."""
        score = 0
        name_lower = elem.name.lower().strip()
        role_lower = elem.role.lower().strip()

        # Block non-productive elements
        for blocked in self._FALLBACK_BLOCKLIST:
            if blocked in name_lower:
                return -100

        # Prefer productive roles
        if role_lower in self._FALLBACK_PREFERRED_ROLES:
            score += 10

        # Prefer known-productive names
        for pref in self._FALLBACK_PREFERRED_NAMES:
            if pref in name_lower:
                score += 20
                break

        # Prefer named elements over unnamed
        if name_lower:
            score += 5

        return score

    def _execute_fallback(
        self,
        page: Page,
        step_idx: int,
        action: TrajectoryAction,
        traj_dir: Path,
    ) -> Optional[TrajectoryStepResult]:
        """
        Smart fallback: when planned action fails, interact with the
        best available productive element (avoiding games/entertainment).
        """
        pre_path = str(traj_dir / f"step_{step_idx:02d}_pre.png")
        pre_state = capture_state(page, pre_path)

        if not pre_state.interactable_elements:
            return None

        # Filter to named elements, then score and sort by relevance
        candidates = [
            e for e in pre_state.interactable_elements if e.name.strip()
        ]
        if not candidates:
            candidates = pre_state.interactable_elements

        # Sort by relevance score (highest first) with small random tiebreaker
        candidates = sorted(
            candidates,
            key=lambda e: (self._fallback_score(e), random.random()),
            reverse=True,
        )

        # Skip elements with negative score (blocked)
        candidates = [e for e in candidates if self._fallback_score(e) >= 0]

        # Use original action type when it makes sense for fallback
        fallback_type = action.action_type if action.action_type in ("click", "double_click", "right_click") else "click"

        for elem in candidates[:5]:
            result = self._interact_with_element(page, elem, fallback_type, action)
            if result:
                elem.bbox = result
                page.wait_for_timeout(
                    self.crawler_config.wait_after_action_ms
                )

                post_path = str(traj_dir / f"step_{step_idx:02d}_post.png")
                post_state = capture_state(page, post_path)

                diff_text, is_navigation = compute_axtree_diff(
                    pre_state.axtree_text, post_state.axtree_text
                )

                return TrajectoryStepResult(
                    step_index=step_idx,
                    action_type=fallback_type,
                    pre_screenshot=pre_path,
                    pre_axtree=pre_state.axtree_text,
                    interacted_element=elem.to_dict(),
                    post_screenshot=post_path,
                    post_axtree=post_state.axtree_text,
                    action_description=f"Fallback ({action.action_type}): {fallback_type} [{elem.role}] \"{elem.name}\"",
                    diff_text=diff_text,
                    is_navigation=is_navigation,
                    timestamp=time.time(),
                )

        return None
