#!/usr/bin/env python3
"""Unit tests for the trajectory Strategy pattern and related components."""
import json
import sys
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure src/ is importable
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root / "src"))


class TestPlannedStrategy(unittest.TestCase):
    """Tests for PlannedStrategy (library/predefined trajectories)."""

    def setUp(self):
        from webos_scrapper.core.types import TrajectoryAction, TrajectoryPlan
        from webos_scrapper.trajectory.runner import PlannedStrategy

        self.actions = [
            TrajectoryAction("click", target_name="Start", description="Open Start menu"),
            TrajectoryAction("double_click", target_name="File Explorer", description="Open Explorer"),
            TrajectoryAction("type", target_name="Search", input_text="hello", description="Type in search"),
        ]
        self.plan = TrajectoryPlan("test_plan_01", "Test Plan", "A test trajectory", actions=self.actions)
        self.strategy = PlannedStrategy(self.plan)

    def test_get_id(self):
        self.assertEqual(self.strategy.get_id(), "test_plan_01")

    def test_get_name(self):
        self.assertEqual(self.strategy.get_name(), "Test Plan")

    def test_get_description(self):
        self.assertEqual(self.strategy.get_description(), "A test trajectory")

    def test_get_next_action_returns_actions_in_order(self):
        a0 = self.strategy.get_next_action(0, None, None)
        self.assertEqual(a0.action_type, "click")
        self.assertEqual(a0.target_name, "Start")

        a1 = self.strategy.get_next_action(1, None, None)
        self.assertEqual(a1.action_type, "double_click")

        a2 = self.strategy.get_next_action(2, None, None)
        self.assertEqual(a2.action_type, "type")
        self.assertEqual(a2.input_text, "hello")

    def test_get_next_action_returns_none_past_end(self):
        self.assertIsNone(self.strategy.get_next_action(3, None, None))
        self.assertIsNone(self.strategy.get_next_action(100, None, None))

    def test_is_complete_always_false(self):
        self.assertFalse(self.strategy.is_complete())

    def test_uses_css_execution_false(self):
        self.assertFalse(self.strategy.uses_css_execution())

    def test_metadata_empty(self):
        self.assertEqual(self.strategy.get_metadata(), {})

    def test_viewport_uses_config(self):
        mock_config = MagicMock()
        mock_config.crawler.viewport_width = 1920
        mock_config.crawler.viewport_height = 1080
        vp = self.strategy.get_viewport(mock_config)
        self.assertEqual(vp, (1920, 1080))


class TestCSSStrategy(unittest.TestCase):
    """Tests for CSSStrategy (CSS selector trajectories)."""

    def setUp(self):
        from webos_scrapper.trajectory.runner import CSSStrategy
        self.steps = [
            "click .lockscreen",
            "waitForTimeout 800",
            "click .signInBtn",
            "click .tsIcon[data-action='MSEDGE']",
        ]
        self.strategy = CSSStrategy("traj_0001", "Open Edge Browser", self.steps)

    def test_get_id(self):
        self.assertEqual(self.strategy.get_id(), "traj_0001")

    def test_get_name(self):
        self.assertEqual(self.strategy.get_name(), "Open Edge Browser")

    def test_uses_css_execution_true(self):
        self.assertTrue(self.strategy.uses_css_execution())

    def test_get_next_action_returns_css_command(self):
        a = self.strategy.get_next_action(0, None, None)
        self.assertEqual(a.action_type, "css_command")
        self.assertEqual(a.target_name, "click .lockscreen")

    def test_get_next_action_returns_none_past_end(self):
        self.assertIsNone(self.strategy.get_next_action(4, None, None))

    def test_viewport_randomized_by_default(self):
        from webos_scrapper.trajectory.runner import VIEWPORT_POOL
        mock_config = MagicMock()
        vp = self.strategy.get_viewport(mock_config)
        self.assertIn(vp, VIEWPORT_POOL)

    def test_viewport_fixed_when_disabled(self):
        from webos_scrapper.trajectory.runner import CSSStrategy
        strategy = CSSStrategy("t1", "test", ["click x"], randomize_viewport=False)
        mock_config = MagicMock()
        mock_config.crawler.viewport_width = 1280
        mock_config.crawler.viewport_height = 720
        self.assertEqual(strategy.get_viewport(mock_config), (1280, 720))

    def test_failed_flag_stops_actions(self):
        self.strategy._failed = True
        self.assertIsNone(self.strategy.get_next_action(0, None, None))
        self.assertTrue(self.strategy.is_complete())


class TestVLMStrategy(unittest.TestCase):
    """Tests for VLMStrategy (online VLM agent)."""

    def setUp(self):
        from webos_scrapper.trajectory.runner import VLMStrategy, VIEWPORT_POOL
        self.objective = {"id": "wiki_01", "name": "Wikipedia: Python", "objective": "Search Python on Wikipedia"}
        self.agent = MagicMock()
        self.agent._objective_completed = False
        self.agent._completion_reason = ""
        self.agent.use_vision = True
        self.agent.model = "test-model"
        self.agent._visited_elements = {}
        self.agent._action_type_counts = {}
        self.agent._consecutive_same_type = 0
        self.agent._last_action_type = ""
        self.agent._action_history = []
        self.agent.get_stats.return_value = {"steps_total": 5}
        self.client = MagicMock()
        self.site_config = {"name": "Win11 React", "catalog": "", "few_shots": "", "objectives": []}
        self.strategy = VLMStrategy(self.objective, self.agent, self.client, self.site_config)

    def test_get_id_contains_objective_id(self):
        self.assertIn("wiki_01", self.strategy.get_id())

    def test_get_name(self):
        self.assertEqual(self.strategy.get_name(), "Online: Wikipedia: Python")

    def test_get_description(self):
        self.assertEqual(self.strategy.get_description(), "Search Python on Wikipedia")

    def test_viewport_is_randomized(self):
        from webos_scrapper.trajectory.runner import VIEWPORT_POOL
        mock_config = MagicMock()
        vp = self.strategy.get_viewport(mock_config)
        self.assertIn(vp, VIEWPORT_POOL)

    def test_is_complete_delegates_to_agent(self):
        self.assertFalse(self.strategy.is_complete())
        self.agent._objective_completed = True
        self.assertTrue(self.strategy.is_complete())

    def test_metadata_includes_vlm_fields(self):
        meta = self.strategy.get_metadata()
        self.assertEqual(meta["trajectory_mode"], "online_llm_agent")
        self.assertEqual(meta["agent_model"], "test-model")
        self.assertIn("vlm_parse_stats", meta)

    def test_on_step_complete_tracks_visited(self):
        from webos_scrapper.core.types import TrajectoryAction
        action = TrajectoryAction("click", target_role="button", target_name="Start")
        self.strategy.on_step_complete(0, action, None)
        key = "click:button:Start"
        self.assertEqual(self.agent._visited_elements[key], 1)
        self.strategy.on_step_complete(1, action, None)
        self.assertEqual(self.agent._visited_elements[key], 2)


class TestSiteConfigs(unittest.TestCase):
    """Tests for site config detection."""

    def test_localhost_3000_matches_win11(self):
        from webos_scrapper.trajectory.site_configs import get_site_config
        cfg = get_site_config("http://localhost:3000/")
        self.assertEqual(cfg["name"], "Win11 React")

    def test_localhost_5173_matches_win11(self):
        from webos_scrapper.trajectory.site_configs import get_site_config
        cfg = get_site_config("http://localhost:5173/")
        self.assertEqual(cfg["name"], "Win11 React")

    def test_unknown_url_falls_back_to_win11(self):
        from webos_scrapper.trajectory.site_configs import get_site_config
        # Win11 React is the only supported site; unknown URLs fall back to it
        cfg = get_site_config("https://random-site.com")
        self.assertEqual(cfg["name"], "Win11 React")


class TestTrajectoryStepResult(unittest.TestCase):
    """Tests for TrajectoryStepResult.to_dict()."""

    def test_to_dict_basic(self):
        from webos_scrapper.core.types import TrajectoryStepResult
        result = TrajectoryStepResult(
            step_index=0, action_type="click",
            pre_screenshot="pre.png", pre_axtree="[button] Start",
            interacted_element={"role": "button", "name": "Start"},
            post_screenshot="post.png", post_axtree="[button] Start [window] Start Menu",
            action_description="Click Start",
        )
        d = result.to_dict()
        self.assertEqual(d["step_index"], 0)
        self.assertEqual(d["action_type"], "click")
        self.assertNotIn("error", d)  # empty error should be omitted
        self.assertNotIn("exploration", d)  # None exploration should be omitted

    def test_to_dict_with_error(self):
        from webos_scrapper.core.types import TrajectoryStepResult
        result = TrajectoryStepResult(
            step_index=1, action_type="click",
            pre_screenshot="", pre_axtree="",
            interacted_element={}, post_screenshot="", post_axtree="",
            action_description="Click X", error="Element not found",
        )
        d = result.to_dict()
        self.assertEqual(d["error"], "Element not found")

    def test_to_dict_with_exploration(self):
        from webos_scrapper.core.types import TrajectoryStepResult
        result = TrajectoryStepResult(
            step_index=2, action_type="click",
            pre_screenshot="", pre_axtree="",
            interacted_element={}, post_screenshot="", post_axtree="",
            action_description="Click Y",
            exploration={"elements_explored": 5},
        )
        d = result.to_dict()
        self.assertEqual(d["exploration"]["elements_explored"], 5)


class TestNormalization(unittest.TestCase):
    """Tests for coordinate normalization in task_gen."""

    def test_normalize_point_center(self):
        from webos_scrapper.annotation.task_gen import normalize_point
        bbox = {"x": 0, "y": 0, "width": 1280, "height": 720}
        point = normalize_point(bbox, 1280, 720, 999)
        self.assertEqual(point, (499, 499))

    def test_normalize_point_clamped(self):
        from webos_scrapper.annotation.task_gen import normalize_point
        bbox = {"x": -100, "y": -50, "width": 50, "height": 50}
        point = normalize_point(bbox, 1280, 720, 999)
        # Center is at (-75, -25), clamped to (0, 0)
        self.assertEqual(point, (0, 0))

    def test_normalize_bbox_clamped_to_viewport(self):
        from webos_scrapper.annotation.task_gen import normalize_bbox
        # Element partially off-screen to the left
        bbox = {"x": -100, "y": 100, "width": 200, "height": 50}
        result = normalize_bbox(bbox, 1280, 720, 999)
        # Should clamp x_start to 0, x_end to 100
        self.assertEqual(result[0], 0)  # x1 clamped
        self.assertGreater(result[2], 0)  # x2 is positive

    def test_normalize_bbox_fully_visible(self):
        from webos_scrapper.annotation.task_gen import normalize_bbox
        bbox = {"x": 640, "y": 360, "width": 100, "height": 50}
        result = normalize_bbox(bbox, 1280, 720, 999)
        self.assertGreater(result[0], 0)
        self.assertGreater(result[1], 0)
        self.assertLessEqual(result[2], 999)
        self.assertLessEqual(result[3], 999)


class TestTrajectoryFiles(unittest.TestCase):
    """Tests that trajectory data files are valid."""

    def test_win11_css_500_valid(self):
        path = _root / "trajectories" / "win11_css_500.jsonl"
        if not path.exists():
            self.skipTest("win11_css_500.jsonl not found")
        with open(path) as f:
            lines = f.read().strip().split("\n")
        self.assertEqual(len(lines), 500)
        for line in lines[:5]:
            t = json.loads(line)
            self.assertIn("id", t)
            self.assertIn("task", t)
            self.assertIn("steps", t)
            self.assertIsInstance(t["steps"], list)
            self.assertGreater(len(t["steps"]), 0)


class TestAntiLoopFixes(unittest.TestCase):
    """Tests that anti-loop bugs are fixed."""

    def test_visited_elements_is_dict_not_set(self):
        from webos_scrapper.trajectory.vlm_agent import LLMTrajectoryAgent
        agent = LLMTrajectoryAgent()
        agent._reset_state()
        self.assertIsInstance(agent._visited_elements, dict)

    def test_visited_elements_counts_correctly(self):
        from webos_scrapper.trajectory.vlm_agent import LLMTrajectoryAgent
        agent = LLMTrajectoryAgent()
        agent._reset_state()
        key = "click:button:Start"
        agent._visited_elements[key] = agent._visited_elements.get(key, 0) + 1
        self.assertEqual(agent._visited_elements[key], 1)
        agent._visited_elements[key] = agent._visited_elements.get(key, 0) + 1
        self.assertEqual(agent._visited_elements[key], 2)

    def test_dataclass_fields_exist(self):
        from webos_scrapper.trajectory.vlm_agent import LLMTrajectoryAgent
        agent = LLMTrajectoryAgent()
        # These should exist as dataclass fields, not require _reset_state()
        self.assertFalse(agent._objective_completed)
        self.assertEqual(agent._completion_reason, "")
        self.assertIsNone(agent._last_axtree_hash)
        self.assertEqual(agent._no_change_count, 0)


if __name__ == "__main__":
    unittest.main()
