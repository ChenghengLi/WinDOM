#!/usr/bin/env python3
"""
run_win11_scrapper.py — Offline trajectory scrapper for Win11 React desktop clone.

Executes 500 Playwright CSS-selector trajectories from trajectories.jsonl,
captures pre/post screenshots and AXTrees at each step, and outputs in
WebOSScrapper's raw trajectory format.

The output can then be processed by run_from_raw.py for Stages 2-6
(annotation, rejection, verification, task generation, assembly).

Usage:
    python run_win11_scrapper.py
    python run_win11_scrapper.py --trajectories path/to/trajectories.jsonl
    python run_win11_scrapper.py --range 0-49          # first 50 trajectories
    python run_win11_scrapper.py --range 100-199       # trajectories 100-199
    python run_win11_scrapper.py --headless false       # show browser
    python run_win11_scrapper.py --explore-interval 3   # DOM scan every 3 steps
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not installed
    def tqdm(iterable, **kwargs):
        return iterable

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent  # WebOSScrapper root
sys.path.insert(0, str(_ROOT / "src"))

from playwright.sync_api import sync_playwright, Page, CDPSession

from webos_scrapper.crawler.dom import (
    BROWSER_ARGS_IFRAME_ACCESS,
    InteractableElement,
    StateSnapshot,
    capture_state,
    compute_axtree_diff,
    extract_interactable_elements,
)
from webos_scrapper.core.config import TrajectoryConfig
from webos_scrapper.exploration.explorer import ElementExplorer


# ──────────────────────────────────────────────────────────────────────────────
# Selector auto-fix — correct known broken patterns at runtime
# ──────────────────────────────────────────────────────────────────────────────

_SELECTOR_FIXES = [
    # .navtitle >> text=X → .navtitle:has-text("X")
    (re.compile(r'\.navtitle >> text=(.+)$'), lambda m: f'.navtitle:has-text("{m.group(1)}")'),
    # .bookbar >> text=X → .bookbar [data-url]:has-text("X")
    (re.compile(r'\.bookbar >> text=(.+)$'), lambda m: f'.bookbar [data-url]:has-text("{m.group(1)}")'),
    # .mlMail >> nth= → .mlMailItem >> nth=
    (re.compile(r'\.mlMail >> nth='), lambda m: '.mlMailItem >> nth='),
    # .mlFolder:has-text("Trash") → .mlFolder:has-text("Deleted Items")
    (re.compile(r'\.mlFolder:has-text\(["\']Trash["\']\)'), lambda m: '.mlFolder:has-text("Deleted Items")'),
    # .iframeWindow → .siteFrame (Edge browser iframe container)
    (re.compile(r'\.iframeWindow\b'), lambda m: '.siteFrame'),
]

def _fix_step_selector(step: str) -> str:
    """Auto-fix known broken selectors in step commands."""
    for prefix in ("click ", "dblclick ", "rightclick ", "hover ", "scroll ", "waitForSelector "):
        if step.startswith(prefix):
            selector = step[len(prefix):]
            for pattern, replacement in _SELECTOR_FIXES:
                new_sel = pattern.sub(replacement, selector)
                if new_sel != selector:
                    return prefix + new_sel
    return step


# ──────────────────────────────────────────────────────────────────────────────
# Step Executor — translates Playwright CSS-selector commands
# ──────────────────────────────────────────────────────────────────────────────

def execute_step(page: Page, step: str, timeout: int = 5000) -> dict:
    """Execute a single trajectory step and return metadata about the action.

    Returns a dict with:
        action_type: str  — click, double_click, right_click, type, key, fill, hover, drag, wait, assert
        target_selector: str — the CSS selector used
        input_text: str | None — text typed/filled
        success: bool
    """
    meta = {
        "action_type": "unknown",
        "target_selector": "",
        "input_text": None,
        "success": True,
    }

    try:
        if step.startswith("click "):
            selector = step[6:]
            meta["action_type"] = "click"
            meta["target_selector"] = selector
            page.locator(selector).first.click(timeout=timeout)

        elif step.startswith("dblclick "):
            selector = step[9:]
            meta["action_type"] = "double_click"
            meta["target_selector"] = selector
            page.locator(selector).first.dblclick(timeout=timeout)

        elif step.startswith("rightclick "):
            selector = step[11:]
            meta["action_type"] = "right_click"
            meta["target_selector"] = selector
            page.locator(selector).first.click(button="right", timeout=timeout)

        elif step.startswith("fill "):
            m = re.match(r"^fill (.+?) with '(.*)'$", step)
            if m:
                meta["action_type"] = "type"
                meta["target_selector"] = m.group(1)
                meta["input_text"] = m.group(2)
                page.locator(m.group(1)).first.fill(m.group(2), timeout=timeout)
            else:
                meta["action_type"] = "type"
                meta["success"] = False
                meta["error"] = f"Malformed fill command: {step[:100]}"

        elif step.startswith("type "):
            m = re.match(r"^type (.+?) with '(.*)'$", step)
            if m:
                meta["action_type"] = "type"
                meta["target_selector"] = m.group(1)
                meta["input_text"] = m.group(2)
                page.locator(m.group(1)).first.type(m.group(2), timeout=timeout, delay=30)
            else:
                meta["action_type"] = "type"
                meta["success"] = False
                meta["error"] = f"Malformed type command: {step[:100]}"

        elif step.startswith("press "):
            key = step[6:]
            meta["action_type"] = "key"
            meta["input_text"] = key
            page.keyboard.press(key)

        elif step.startswith("hover "):
            selector = step[6:]
            meta["action_type"] = "hover"
            meta["target_selector"] = selector
            page.locator(selector).first.hover(timeout=timeout)

        elif step.startswith("drag "):
            m = re.match(r"^drag (.+?) from (\d+),(\d+) to (\d+),(\d+)$", step)
            if m:
                meta["action_type"] = "drag"
                meta["target_selector"] = m.group(1)
                el = page.locator(m.group(1)).first
                box = el.bounding_box(timeout=timeout)
                if box:
                    sx = box["x"] + int(m.group(2))
                    sy = box["y"] + int(m.group(3))
                    ex = box["x"] + int(m.group(4))
                    ey = box["y"] + int(m.group(5))
                    page.mouse.move(sx, sy)
                    page.mouse.down()
                    page.mouse.move(ex, ey, steps=10)
                    page.mouse.up()
                else:
                    meta["success"] = False
                    meta["error"] = "Drag failed: element has no bounding box"
            else:
                meta["action_type"] = "drag"
                meta["success"] = False
                meta["error"] = f"Malformed drag command: {step[:100]}"

        elif step.startswith("assertText "):
            m = re.match(r"^assertText (.+?) '(.*)'$", step)
            if m:
                meta["action_type"] = "assert"
                meta["target_selector"] = m.group(1)
                text = page.locator(m.group(1)).first.text_content(timeout=timeout)
                if not text or m.group(2) not in text:
                    meta["success"] = False

        elif step.startswith("assertVisible "):
            selector = step[14:]
            meta["action_type"] = "assert"
            meta["target_selector"] = selector
            visible = page.locator(selector).first.is_visible()
            if not visible:
                meta["success"] = False

        elif step.startswith("scroll "):
            selector = step[7:]
            meta["action_type"] = "scroll"
            meta["target_selector"] = selector
            el = page.locator(selector).first
            el.scroll_into_view_if_needed(timeout=timeout)
            el.evaluate("e => e.scrollBy(0, 300)")

        elif step.startswith("waitForTimeout "):
            ms = int(step[15:])
            meta["action_type"] = "wait"
            page.wait_for_timeout(ms)

        elif step.startswith("waitForSelector "):
            selector = step[16:]
            meta["action_type"] = "wait"
            meta["target_selector"] = selector
            page.wait_for_selector(selector, timeout=15000)

    except Exception as e:
        meta["success"] = False
        meta["error"] = str(e)[:200]

    return meta


# ──────────────────────────────────────────────────────────────────────────────
# Element Info Capture — get bbox and ARIA info for the interacted element
# ──────────────────────────────────────────────────────────────────────────────

def get_element_info(page: Page, selector: str) -> dict:
    """Get bounding box and accessible info for a CSS selector."""
    if not selector:
        return {
            "role": "unknown",
            "name": "",
            "description": "",
            "bbox": {"x": 0, "y": 0, "width": 0, "height": 0},
        }

    try:
        loc = page.locator(selector).first
        if loc.count() == 0:
            return {
                "role": "unknown",
                "name": selector,
                "description": "",
                "bbox": {"x": 0, "y": 0, "width": 0, "height": 0},
            }

        box = loc.bounding_box(timeout=2000)
        bbox = box if box else {"x": 0, "y": 0, "width": 0, "height": 0}

        # Try to get ARIA role and accessible name
        try:
            aria_info = loc.evaluate("""el => {
                const role = el.getAttribute('role') || el.tagName.toLowerCase();
                const name = el.getAttribute('aria-label')
                    || el.getAttribute('title')
                    || el.textContent?.trim()?.substring(0, 100)
                    || '';
                return { role, name };
            }""")
        except Exception:
            aria_info = {"role": "unknown", "name": ""}

        return {
            "role": aria_info.get("role", "unknown"),
            "name": aria_info.get("name", ""),
            "description": selector,
            "bbox": bbox,
        }
    except Exception:
        return {
            "role": "unknown",
            "name": selector,
            "description": "",
            "bbox": {"x": 0, "y": 0, "width": 0, "height": 0},
        }


# ──────────────────────────────────────────────────────────────────────────────
# Exploration — uses the project's ElementExplorer for full element discovery
# ──────────────────────────────────────────────────────────────────────────────
# ElementExplorer is imported from webos_scrapper.exploration.explorer
# It handles: 4 locator strategies, iframe search, hover + reset, bbox capture


# ──────────────────────────────────────────────────────────────────────────────
# Realistic Viewport Sizes
# ──────────────────────────────────────────────────────────────────────────────

# Common desktop/laptop screen resolutions (16:9, 16:10, 3:2 ratios)
VIEWPORT_POOL = [
    # Full HD and variants (most common — weighted)
    (1920, 1080),   # 1080p — standard desktop
    (1920, 1080),   # duplicate for higher weight
    (1920, 1080),   # duplicate for higher weight
    (1600, 900),    # HD+ laptop
    (1600, 900),    # duplicate for higher weight
    (1366, 768),    # most common laptop resolution
    (1366, 768),    # duplicate for higher weight
    (1280, 720),    # 720p
    (1280, 720),    # duplicate for higher weight
    # Higher res
    (2560, 1440),   # 1440p / QHD
    (1920, 1200),   # 16:10 WUXGA
    (1680, 1050),   # 16:10 WSXGA+
    (1440, 900),    # 16:10 WXGA+
    (1280, 800),    # 16:10 WXGA
    # Surface / tablet-like
    (2736, 1824),   # Surface Pro (3:2)
    (2256, 1504),   # Surface Laptop (3:2)
    (1536, 1024),   # Surface Go (3:2)
    # Removed: 1024x768, 1280x1024 — too small for Win11 desktop apps
]


# ──────────────────────────────────────────────────────────────────────────────
# Main Scrapper
# ──────────────────────────────────────────────────────────────────────────────

def run_scrapper(
    trajectories_path: str,
    output_dir: str,
    url: str = "http://localhost:3000/",
    traj_range: str = None,
    headless: bool = True,
    randomize_viewport: bool = True,
    viewport_width: int = 1280,
    viewport_height: int = 720,
    explore_interval: int = 3,
    max_explore_elements: int = 25,
    action_timeout: int = 5000,
    worker_id: int = None,
    resume: bool = False,
):
    """Execute Win11 React trajectories and save in WebOSScrapper format."""

    # Load trajectories
    with open(trajectories_path) as f:
        lines = f.read().strip().split("\n")
    all_trajs = [json.loads(line) for line in lines]

    if traj_range:
        start, end = traj_range.split("-")
        all_trajs = all_trajs[int(start): int(end) + 1]

    output = Path(output_dir)
    screenshots_dir = output / "screenshots"
    raw_dir = output / "raw_trajectories"
    traj_out_dir = output / "trajectories"
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    traj_out_dir.mkdir(parents=True, exist_ok=True)

    # Resume: skip already-completed trajectories
    already_done = set()
    if resume:
        for p in traj_out_dir.glob("*.json"):
            already_done.add(p.stem)
        if already_done:
            all_trajs = [t for t in all_trajs if t["id"] not in already_done]

    if worker_id is None:
        # Solo mode: show banner
        print()
        print("  ╔══════════════════════════════════════════════════════════════╗")
        print("  ║  Win11 React — Offline Trajectory Scrapper                  ║")
        print("  ╚══════════════════════════════════════════════════════════════╝")
        print()
        print(f"  Trajectories:  {trajectories_path}")
        print(f"  URL:           {url}")
        print(f"  Output:        {output}")
        print(f"  Count:         {len(all_trajs)} trajectories")
        if resume and already_done:
            print(f"  Resume:        skipping {len(already_done)} already completed")
        print(f"  Headless:      {headless}")
        if randomize_viewport:
            print(f"  Viewport:      randomized ({len(VIEWPORT_POOL)} resolutions)")
        else:
            print(f"  Viewport:      fixed {viewport_width}x{viewport_height}")
        print(f"  Explore:       every {explore_interval} steps, max {max_explore_elements} elements")
        print()

    # Progress file for parallel dashboard
    progress_dir = output / ".progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_file = progress_dir / f"worker_{worker_id if worker_id is not None else 'solo'}.json"

    all_results = []
    total_steps = 0
    total_captured = 0
    total_errors = 0
    pipeline_start = time.time()
    total_to_process = len(all_trajs)
    is_worker = worker_id is not None  # suppress tqdm/prints in worker mode

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=headless,
            args=BROWSER_ARGS_IFRAME_ACCESS,
        )

        if is_worker:
            # Worker mode: stdout is piped, tqdm would be garbled — use plain iterator
            iterable = all_trajs
        else:
            # Solo mode: show nice tqdm progress bar
            iterable = tqdm(
                all_trajs,
                desc="  Scrapping",
                unit="traj",
                ncols=100,
                bar_format="  {l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
                leave=True,
                dynamic_ncols=False,
            )

        for traj_idx, traj in enumerate(iterable):
            traj_id = traj["id"]
            task = traj["task"]
            steps = traj["steps"]
            traj_start = time.time()

            # Pick viewport for this trajectory
            if randomize_viewport:
                vp_w, vp_h = random.choice(VIEWPORT_POOL)
            else:
                vp_w, vp_h = viewport_width, viewport_height

            if not is_worker:
                iterable.set_postfix_str(f"{traj_id} ({vp_w}x{vp_h})", refresh=True)

            traj_screenshot_dir = screenshots_dir / traj_id
            traj_screenshot_dir.mkdir(parents=True, exist_ok=True)

            # Exploration subfolder
            (traj_screenshot_dir / "explorations").mkdir(exist_ok=True)

            context = browser.new_context(
                viewport={"width": vp_w, "height": vp_h},
            )
            page = context.new_page()
            page.set_default_timeout(15000)

            # Create ElementExplorer for this trajectory's viewport
            traj_config = TrajectoryConfig(
                explore_interval=explore_interval,
                max_explore_elements=max_explore_elements,
            )
            explorer = ElementExplorer(traj_config, vp_w, vp_h)

            step_results = []
            last_error = ""

            try:
                # Retry page load up to 3 times (30 browsers can overload localhost)
                for _attempt in range(3):
                    try:
                        page.goto(url, wait_until="networkidle", timeout=20000)
                        break
                    except Exception:
                        if _attempt == 2:
                            raise
                        page.wait_for_timeout(2000 + random.randint(0, 3000))
                page.wait_for_timeout(2000)

                for step_idx, step_cmd in enumerate(steps):
                    total_steps += 1

                    # Skip wait/assert steps for screenshot capture (they don't change UI)
                    is_ui_action = not (
                        step_cmd.startswith("waitFor")
                        or step_cmd.startswith("assert")
                    )

                    # Capture pre-screenshot + AXTree for UI actions
                    pre_path = f"screenshots/{traj_id}/step_{step_idx:02d}_pre.png"
                    pre_full = output / pre_path

                    if is_ui_action:
                        # Wait for UI to settle before pre-screenshot
                        page.wait_for_timeout(300)
                        try:
                            pre_state = capture_state(page, str(pre_full))
                            pre_axtree = pre_state.axtree_text
                        except Exception:
                            page.screenshot(path=str(pre_full))
                            pre_axtree = ""
                    else:
                        pre_axtree = ""

                    # Execute step
                    step_cmd = _fix_step_selector(step_cmd)
                    step_meta = execute_step(page, step_cmd, timeout=action_timeout)

                    if not step_meta["success"]:
                        err = step_meta.get("error", "assertion failed")
                        last_error = f"step {step_idx}: {err[:100]}"
                        if not is_worker:
                            iterable.write(f"  ✗ {traj_id} step {step_idx}: {step_cmd[:50]} -> {err[:60]}")
                        total_errors += 1
                        # Record error step and break
                        step_results.append({
                            "step_index": step_idx,
                            "action_type": step_meta["action_type"],
                            "pre_screenshot": pre_path if is_ui_action else "",
                            "pre_axtree": pre_axtree,
                            "interacted_element": get_element_info(page, step_meta["target_selector"]) if step_meta["target_selector"] else {},
                            "post_screenshot": "",
                            "post_axtree": "",
                            "action_description": step_cmd,
                            "error": err[:200],
                            "timestamp": time.time(),
                        })
                        break

                    # Capture post-screenshot + AXTree for UI actions
                    if is_ui_action:
                        # Wait for UI animations/rendering to complete
                        page.wait_for_timeout(500)

                        post_path = f"screenshots/{traj_id}/step_{step_idx:02d}_post.png"
                        post_full = output / post_path

                        try:
                            post_state = capture_state(page, str(post_full))
                            post_axtree = post_state.axtree_text
                        except Exception:
                            page.screenshot(path=str(post_full))
                            post_axtree = ""

                        # Compute diff
                        diff_text = ""
                        is_navigation = False
                        if pre_axtree and post_axtree:
                            try:
                                diff_text, is_navigation = compute_axtree_diff(
                                    pre_axtree, post_axtree
                                )
                            except Exception:
                                pass

                        # Get interacted element info
                        elem_info = get_element_info(page, step_meta["target_selector"])

                        step_result = {
                            "step_index": step_idx,
                            "action_type": step_meta["action_type"],
                            "pre_screenshot": pre_path,
                            "pre_axtree": pre_axtree,
                            "interacted_element": elem_info,
                            "post_screenshot": post_path,
                            "post_axtree": post_axtree,
                            "action_description": step_cmd,
                            "diff_text": diff_text,
                            "is_navigation": is_navigation,
                            "timestamp": time.time(),
                        }

                        # Exploration: scan DOM periodically using ElementExplorer
                        if explore_interval > 0 and step_idx % explore_interval == 0:
                            try:
                                explore_dir = traj_screenshot_dir / "explorations"
                                report = explorer.explore_page(
                                    page, step_idx, explore_dir,
                                    test_interactions=True,
                                )
                                if report.elements_explored > 0:
                                    exploration_dict = report.to_dict()
                                    # Convert absolute paths to relative (for portability
                                    # and compatibility with task_gen pipeline)
                                    output_str = str(output) + os.sep
                                    output_posix = str(output).replace("\\", "/") + "/"
                                    for elem in exploration_dict.get("explored_elements", []):
                                        for key in ("pre_screenshot", "post_screenshot"):
                                            if key in elem and elem[key]:
                                                p = elem[key].replace("\\", "/")
                                                if p.startswith(output_posix):
                                                    elem[key] = p[len(output_posix):]
                                                elif p.startswith(output_str):
                                                    elem[key] = p[len(output_str):]
                                    step_result["exploration"] = exploration_dict
                            except Exception:
                                pass

                        step_results.append(step_result)
                        total_captured += 1

            except Exception as e:
                total_errors += 1
                last_error = str(e)[:150]
                if not is_worker:
                    iterable.write(f"  ✗ {traj_id}: navigation error: {e}")
            finally:
                try:
                    page.close()
                    context.close()
                except Exception:
                    pass

            if not step_results:
                if not is_worker:
                    iterable.write(f"  ○ {traj_id}: no steps captured")
                # Update progress — count as done (failed) so dashboard moves forward
                try:
                    progress_data = {
                        "worker_id": worker_id,
                        "done": traj_idx + 1,
                        "total": total_to_process,
                        "errors": total_errors,
                        "current_traj": traj_id,
                        "steps_captured": total_captured,
                        "elapsed": time.time() - pipeline_start,
                        "last_error": last_error,
                    }
                    with open(progress_file, "w") as pf:
                        json.dump(progress_data, pf)
                except Exception:
                    pass
                continue

            # Build trajectory result
            traj_data = {
                "url": url,
                "trajectory_id": traj_id,
                "trajectory_name": task,
                "trajectory_description": task,
                "num_steps": len(step_results),
                "viewport": {"width": vp_w, "height": vp_h},
                "steps": step_results,
            }

            # Save individual trajectory JSON
            with open(traj_out_dir / f"{traj_id}.json", "w") as f:
                json.dump(traj_data, f, indent=2)

            all_results.append(traj_data)
            elapsed = time.time() - traj_start
            ui_steps = len([s for s in step_results if s.get("pre_screenshot")])
            if not is_worker:
                iterable.set_postfix_str(
                    f"{traj_id} OK ({ui_steps}st, {elapsed:.0f}s) {len(all_results)}/{total_to_process}",
                    refresh=True,
                )

            # Write progress file for dashboard
            try:
                progress_data = {
                    "worker_id": worker_id,
                    "done": traj_idx + 1,
                    "total": total_to_process,
                    "errors": total_errors,
                    "current_traj": traj_id,
                    "steps_captured": total_captured,
                    "elapsed": time.time() - pipeline_start,
                }
                with open(progress_file, "w") as pf:
                    json.dump(progress_data, pf)
            except Exception:
                pass

        browser.close()

    # Save merged raw trajectories (per-worker if parallel)
    raw_filename = f"worker_{worker_id}.json" if worker_id is not None else "all_trajectories.json"
    with open(raw_dir / raw_filename, "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    elapsed = time.time() - pipeline_start
    minutes = int(elapsed // 60)
    secs = elapsed % 60

    if worker_id is None:
        # Solo mode: show completion banner
        print()
        print("  ╔══════════════════════════════════════════════════════════════╗")
        print("  ║  SCRAPPING COMPLETE                                         ║")
        print("  ╚══════════════════════════════════════════════════════════════╝")
        print()
        print(f"  Total time:        {minutes}m {secs:.0f}s")
        print(f"  Trajectories:      {len(all_results)}/{len(all_trajs)} succeeded")
        print(f"  Total steps:       {total_steps}")
        print(f"  Steps captured:    {total_captured}")
        print(f"  Errors:            {total_errors}")
        print(f"  Output:            {output}")
        print()
        print(f"  Next: run_from_raw.py --config config_win11react.yml --source {output}")
        print()

    # Save summary
    summary = {
        "elapsed_seconds": elapsed,
        "trajectories_total": len(all_trajs),
        "trajectories_succeeded": len(all_results),
        "total_steps": total_steps,
        "steps_captured": total_captured,
        "errors": total_errors,
        "output_dir": str(output),
        "url": url,
    }
    summary_filename = f"scrapper_summary_worker_{worker_id}.json" if worker_id is not None else "scrapper_summary.json"
    with open(output / summary_filename, "w") as f:
        json.dump(summary, f, indent=2)

    return all_results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Offline trajectory scrapper for Win11 React desktop clone",
    )
    parser.add_argument(
        "--trajectories",
        default=str(_ROOT / "trajectories" / "win11_css_500.jsonl"),
        help="Path to trajectories file (default: trajectories/win11_css_500.jsonl)",
    )
    parser.add_argument(
        "--output", default="./outputs/dataset_win11react",
        help="Output directory (default: ./outputs/dataset_win11react)",
    )
    parser.add_argument(
        "--url", default="http://localhost:3000/",
        help="Win11 React URL (default: http://localhost:3000/)",
    )
    parser.add_argument(
        "--range", default=None,
        help="Trajectory range e.g. '0-49' for first 50",
    )
    parser.add_argument(
        "--headless", default="true",
        help="Run headless (default: true)",
    )
    parser.add_argument(
        "--explore-interval", type=int, default=3,
        help="DOM scan every N steps (0 to disable, default: 3)",
    )
    parser.add_argument(
        "--max-explore-elements", type=int, default=25,
        help="Max elements to explore per scan (default: 25)",
    )
    parser.add_argument(
        "--timeout", type=int, default=10000,
        help="Action timeout in ms (default: 10000)",
    )
    parser.add_argument(
        "--no-randomize-viewport", action="store_true",
        help="Disable viewport randomization (use fixed 1280x720)",
    )
    parser.add_argument(
        "--viewport", default="1280x720",
        help="Fixed viewport WxH when randomization is off (default: 1280x720)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last run — skip trajectories that already have output",
    )
    parser.add_argument(
        "--worker-id", type=int, default=None,
        help="Worker ID for parallel execution (used internally by launcher)",
    )
    args = parser.parse_args()

    vp_parts = args.viewport.split("x")
    vp_w = int(vp_parts[0])
    vp_h = int(vp_parts[1])

    run_scrapper(
        trajectories_path=args.trajectories,
        output_dir=args.output,
        url=args.url,
        traj_range=args.range,
        headless=args.headless.lower() != "false",
        randomize_viewport=not args.no_randomize_viewport,
        viewport_width=vp_w,
        viewport_height=vp_h,
        explore_interval=args.explore_interval,
        max_explore_elements=args.max_explore_elements,
        action_timeout=args.timeout,
        worker_id=args.worker_id,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
