"""
Unified Trajectory Runner — Strategy Pattern

Consolidates 3 trajectory execution paths into one runner with pluggable strategies:
- VLMStrategy:     Online VLM agent decides each step (Claude/GPT vision)
- PlannedStrategy: Pre-planned TrajectoryAction list (library/predefined)
- CSSStrategy:     CSS selector commands from JSONL (Win11 React offline)

Usage:
    strategy = VLMStrategy(objective, agent, client, site_config)
    runner = TrajectoryRunner(config, strategy, output_dir, agent_id, pbar)
    result = runner.run()  # returns trajectory dict or None
"""
import json
import random
import shutil
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from threading import Lock
from typing import Optional

from webos_scrapper.core.types import TrajectoryAction, TrajectoryPlan, TrajectoryStepResult

_print_lock = Lock()


def _safe_print(*args):
    from tqdm import tqdm
    with _print_lock:
        tqdm.write(" ".join(str(a) for a in args))


# Common viewport pool for randomization
VIEWPORT_POOL = [
    (1920, 1080), (1920, 1080), (1920, 1080),  # most common
    (1600, 900), (1600, 900),
    (1366, 768), (1366, 768),
    (1280, 720), (1280, 720),
    (2560, 1440), (1920, 1200), (1680, 1050),
    (1440, 900), (1280, 800),
    # Removed 1024x768 and 1280x1024 — too small for Win11 desktop apps
]


# ──────────────────────────────────────────────────────────────────────────────
# Strategy ABC
# ──────────────────────────────────────────────────────────────────────────────

class TrajectoryStrategy(ABC):
    """Decides what action to take at each step of a trajectory."""

    @abstractmethod
    def get_id(self) -> str:
        """Unique trajectory identifier."""

    @abstractmethod
    def get_name(self) -> str:
        """Human-readable trajectory name."""

    @abstractmethod
    def get_description(self) -> str:
        """What this trajectory is about."""

    def get_viewport(self, config) -> tuple:
        """Return (width, height). Override to randomize."""
        return config.crawler.viewport_width, config.crawler.viewport_height

    @abstractmethod
    def get_next_action(self, step_idx: int, state, page) -> Optional[TrajectoryAction]:
        """Return the next action, or None to stop."""

    def on_step_complete(self, step_idx: int, action: TrajectoryAction, result):
        """Called after each step executes. Override for tracking."""
        pass

    def is_complete(self) -> bool:
        """Whether the trajectory should stop early."""
        return False

    def get_metadata(self) -> dict:
        """Extra fields to include in the trajectory output dict."""
        return {}

    def uses_css_execution(self) -> bool:
        """Whether this strategy uses direct CSS selector execution."""
        return False

    def handles_own_login(self) -> bool:
        """Whether the strategy handles login itself (skip _maybe_login)."""
        return False


# ──────────────────────────────────────────────────────────────────────────────
# VLM Strategy — online agent, VLM decides each step
# ──────────────────────────────────────────────────────────────────────────────

class VLMStrategy(TrajectoryStrategy):
    """Online VLM agent — decides each action from screenshot + AXTree."""

    def __init__(self, objective: dict, agent, openai_client, site_config: dict,
                 max_steps: int = 30):
        self.objective = objective
        self.agent = agent
        self.client = openai_client
        self.site_config = site_config
        self.max_steps = max_steps
        self.agent._reset_state()

    def get_id(self) -> str:
        return f"online_{self.objective['id']}_{uuid.uuid4().hex[:8]}"

    def get_name(self) -> str:
        return f"Online: {self.objective['name']}"

    def get_description(self) -> str:
        return self.objective["objective"]

    def get_viewport(self, config) -> tuple:
        return random.choice(VIEWPORT_POOL)

    def get_next_action(self, step_idx, state, page) -> Optional[TrajectoryAction]:
        from webos_scrapper.crawler.dom import capture_state
        # Check screen changed (anti-loop)
        screen_changed = self.agent._check_screen_changed(state.axtree_text)
        if not screen_changed and step_idx > 0:
            _safe_print(f"    ⚠ Screen unchanged at step {step_idx} "
                       f"(no_change_count={self.agent._no_change_count})")

        ss_path = getattr(state, 'screenshot_path', None)
        action = self.agent._decide_next_action(
            openai_client=self.client,
            axtree=state.axtree_text,
            screenshot_path=ss_path if self.agent.use_vision else None,
            objective=self.objective,
            step=step_idx + 1,
            max_steps=self.max_steps,
            site_config=self.site_config,
        )
        return action

    def on_step_complete(self, step_idx, action, result):
        if action is None:
            return
        visit_key = f"{action.action_type}:{action.target_role}:{action.target_name}"
        self.agent._visited_elements[visit_key] = self.agent._visited_elements.get(visit_key, 0) + 1
        atype = action.action_type
        self.agent._action_type_counts[atype] = self.agent._action_type_counts.get(atype, 0) + 1
        if atype == self.agent._last_action_type:
            self.agent._consecutive_same_type += 1
        else:
            self.agent._consecutive_same_type = 0
        self.agent._last_action_type = atype
        self.agent._action_history.append({
            "step": step_idx + 1,
            "action": atype,
            "target": action.target_name or "",
            "desc": (action.description or "")[:50],
        })

    def is_complete(self) -> bool:
        return self.agent._objective_completed

    def get_metadata(self) -> dict:
        return {
            "trajectory_mode": "online_llm_agent",
            "agent_model": self.agent.model,
            "objective_completed": self.agent._objective_completed,
            "completion_reason": self.agent._completion_reason if self.agent._objective_completed else None,
            "vlm_parse_stats": self.agent.get_stats(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Planned Strategy — pre-planned TrajectoryAction list
# ──────────────────────────────────────────────────────────────────────────────

class PlannedStrategy(TrajectoryStrategy):
    """Executes a pre-planned list of TrajectoryActions (library/predefined)."""

    def __init__(self, plan: TrajectoryPlan):
        self.plan = plan
        self._step_idx = 0

    def get_id(self) -> str:
        return self.plan.trajectory_id

    def get_name(self) -> str:
        return self.plan.name

    def get_description(self) -> str:
        return self.plan.description

    def get_next_action(self, step_idx, state, page) -> Optional[TrajectoryAction]:
        if step_idx >= len(self.plan.actions):
            return None
        return self.plan.actions[step_idx]

    def is_complete(self) -> bool:
        return False  # runs until all actions are done


# ──────────────────────────────────────────────────────────────────────────────
# CSS Strategy — CSS selector commands from JSONL
# ──────────────────────────────────────────────────────────────────────────────

class CSSStrategy(TrajectoryStrategy):
    """Executes CSS selector commands from offline trajectory JSONL."""

    def __init__(self, traj_id: str, task: str, steps: list,
                 randomize_viewport: bool = True):
        self.traj_id = traj_id
        self.task = task
        self.steps = steps
        self.randomize_viewport = randomize_viewport
        self._current_step = 0
        self._failed = False

    def get_id(self) -> str:
        return self.traj_id

    def get_name(self) -> str:
        return self.task

    def get_description(self) -> str:
        return self.task

    def get_viewport(self, config) -> tuple:
        if self.randomize_viewport:
            return random.choice(VIEWPORT_POOL)
        return config.crawler.viewport_width, config.crawler.viewport_height

    def get_next_action(self, step_idx, state, page) -> Optional[TrajectoryAction]:
        if step_idx >= len(self.steps) or self._failed:
            return None
        step_cmd = self.steps[step_idx]
        # Convert CSS command to TrajectoryAction
        return TrajectoryAction(
            action_type="css_command",
            target_name=step_cmd,
            description=step_cmd,
        )

    def uses_css_execution(self) -> bool:
        return True

    def handles_own_login(self) -> bool:
        return True  # CSS trajectories include their own lockscreen/login steps

    def is_complete(self) -> bool:
        return self._failed


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory Runner — unified executor
# ──────────────────────────────────────────────────────────────────────────────

class TrajectoryRunner:
    """Unified trajectory executor.

    Handles browser lifecycle, state capture, exploration, and result
    collection. Delegates action decisions to the TrajectoryStrategy.
    """

    def __init__(self, config, strategy: TrajectoryStrategy, output_dir,
                 agent_id: int = 0, pbar=None):
        self.config = config
        self.strategy = strategy
        self.output_dir = Path(output_dir)
        self.agent_id = agent_id
        self.pbar = pbar

    def run(self) -> Optional[dict]:
        """Execute the trajectory and return the result dict, or None on failure."""
        from playwright.sync_api import sync_playwright
        from webos_scrapper.crawler.dom import capture_state, BROWSER_ARGS_IFRAME_ACCESS
        from webos_scrapper.crawler.browser import OSCrawler
        from webos_scrapper.exploration.explorer import ElementExplorer

        traj_id = self.strategy.get_id()
        vp_w, vp_h = self.strategy.get_viewport(self.config)
        max_steps = self.config.trajectory.max_steps_per_trajectory
        steps_results = []

        with sync_playwright() as p:
            # ── Browser setup ────────────────────────────────────
            browser_type = getattr(p, self.config.crawler.browser, p.chromium)
            launch_kwargs = {"headless": self.config.crawler.headless}
            if self.config.crawler.browser != "firefox":
                launch_kwargs["args"] = BROWSER_ARGS_IFRAME_ACCESS
            browser = browser_type.launch(**launch_kwargs)

            ua = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:122.0) "
                "Gecko/20100101 Firefox/122.0"
            ) if self.config.crawler.browser == "firefox" else (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
            context = browser.new_context(
                viewport={"width": vp_w, "height": vp_h},
                user_agent=ua,
            )

            crawler = OSCrawler(self.config.crawler, self.config.trajectory, str(self.output_dir))
            explorer = ElementExplorer(self.config.trajectory, vp_w, vp_h)
            page = context.new_page()
            page.set_default_timeout(self.config.crawler.timeout_ms)

            traj_dir = self.output_dir / "screenshots" / traj_id
            traj_dir.mkdir(parents=True, exist_ok=True)

            try:
                if self.pbar:
                    self.pbar.set_postfix_str(f"🔗 Loading {self.strategy.get_name()[:25]}…")

                page.goto(
                    self.config.url,
                    wait_until="networkidle",
                    timeout=self.config.crawler.timeout_ms,
                )
                page.wait_for_timeout(self.config.crawler.page_load_wait_ms)

                # Skip login for strategies that include their own login steps
                if not self.strategy.handles_own_login():
                    crawler._maybe_login(page)

                # ── Step loop ────────────────────────────────────
                for step_idx in range(max_steps):
                    try:
                        # Capture current state
                        ss_path = str(traj_dir / f"step_{step_idx:03d}_before.png")
                        state = capture_state(page, ss_path)

                        # Ask strategy what to do
                        action = self.strategy.get_next_action(step_idx, state, page)
                        if action is None:
                            break

                        # Execute the action
                        if self.strategy.uses_css_execution():
                            result = self._execute_css_step(
                                page, step_idx, action.target_name, traj_dir, state
                            )
                        else:
                            result = crawler._execute_action(page, step_idx, action, traj_dir)
                            if result is None:
                                result = crawler._execute_fallback(page, step_idx, action, traj_dir)

                        if result:
                            step_dict = result if isinstance(result, dict) else result.to_dict()

                            # Exploration at intervals (observation-only)
                            if explorer.should_explore(step_idx):
                                explore_dir = traj_dir / "explorations"
                                exploration = explorer.explore_page(
                                    page, step_idx, explore_dir,
                                )
                                step_dict["exploration"] = exploration.to_dict()

                            steps_results.append(step_dict)
                            if self.pbar:
                                self.pbar.set_postfix_str(
                                    f"Agent {self.agent_id} │ {self.strategy.get_name()[:20]} │ "
                                    f"step {step_idx + 1}/{max_steps}"
                                )

                        # Let strategy track progress
                        self.strategy.on_step_complete(step_idx, action, result)

                    except Exception as e:
                        _safe_print(f"    ⚠ Agent {self.agent_id}, step {step_idx}: {e}")
                        continue

            except Exception as e:
                _safe_print(f"    ✗ Agent {self.agent_id} failed: {e}")
            finally:
                try:
                    page.close()
                except Exception:
                    pass
                try:
                    context.close()
                except Exception:
                    pass
                try:
                    browser.close()
                except Exception:
                    pass

        if self.pbar:
            self.pbar.update(1)

        return self._build_result(traj_id, steps_results, vp_w, vp_h)

    def _execute_css_step(self, page, step_idx, step_cmd, traj_dir, pre_state):
        """Execute a CSS-selector command and return a step result dict."""
        from webos_scrapper.crawler.dom import compute_axtree_diff

        # Import CSS execution helpers
        import sys
        runners_dir = str(Path(__file__).resolve().parent.parent.parent.parent / "runners")
        if runners_dir not in sys.path:
            sys.path.insert(0, runners_dir)
        from run_win11_scrapper import execute_step, _fix_step_selector, get_element_info

        # Skip non-UI steps
        if step_cmd.startswith(("waitFor", "assert")):
            execute_step(page, step_cmd, timeout=5000)
            return None

        step_cmd = _fix_step_selector(step_cmd)
        step_meta = execute_step(page, step_cmd, timeout=5000)

        if not step_meta["success"]:
            # Mark CSS strategy as failed on error
            if hasattr(self.strategy, '_failed'):
                self.strategy._failed = True
            return None

        # Wait for UI to settle
        page.wait_for_timeout(500)

        # Capture post-state
        post_path = str(traj_dir / f"step_{step_idx:03d}_post.png")
        from webos_scrapper.crawler.dom import capture_state
        post_state = capture_state(page, post_path)

        diff_text, is_navigation = "", False
        if pre_state.axtree_text and post_state.axtree_text:
            try:
                diff_text, is_navigation = compute_axtree_diff(
                    pre_state.axtree_text, post_state.axtree_text
                )
            except Exception:
                pass

        elem_info = get_element_info(page, step_meta["target_selector"])

        return {
            "step_index": step_idx,
            "action_type": step_meta["action_type"],
            "pre_screenshot": str(traj_dir / f"step_{step_idx:03d}_before.png"),
            "pre_axtree": pre_state.axtree_text,
            "interacted_element": elem_info,
            "post_screenshot": post_path,
            "post_axtree": post_state.axtree_text,
            "action_description": step_cmd,
            "diff_text": diff_text,
            "is_navigation": is_navigation,
            "timestamp": time.time(),
        }

    def _build_result(self, traj_id, steps_results, vp_w, vp_h) -> Optional[dict]:
        """Build the trajectory result dict with success filtering."""
        if not steps_results:
            # Clean up empty screenshot directory
            traj_ss_dir = self.output_dir / "screenshots" / traj_id
            if traj_ss_dir.exists():
                shutil.rmtree(traj_ss_dir, ignore_errors=True)
            return None

        trajectory_data = {
            "url": self.config.url,
            "trajectory_id": traj_id,
            "trajectory_name": self.strategy.get_name(),
            "trajectory_description": self.strategy.get_description(),
            "num_steps": len(steps_results),
            "viewport": {"width": vp_w, "height": vp_h},
            "steps": steps_results,
            **self.strategy.get_metadata(),
        }

        # Success filter: skip trajectories with too few meaningful actions
        meaningful_steps = sum(
            1 for s in steps_results
            if s.get("action_type") in ("click", "double_click", "right_click", "type", "key", "drag")
            and s.get("interacted_element", {}).get("name")
        )
        is_successful = self.strategy.is_complete() or meaningful_steps >= 3

        if not is_successful:
            _safe_print(
                f"    ⊘ Agent {self.agent_id}: Trajectory filtered "
                f"(completed={self.strategy.is_complete()}, meaningful={meaningful_steps})"
            )
            traj_ss_dir = self.output_dir / "screenshots" / traj_id
            if traj_ss_dir.exists():
                shutil.rmtree(traj_ss_dir, ignore_errors=True)
            return None

        # Save trajectory JSON
        traj_path = self.output_dir / "trajectories" / f"{traj_id}.json"
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        with open(traj_path, "w") as f:
            json.dump(trajectory_data, f, indent=2)

        return trajectory_data
