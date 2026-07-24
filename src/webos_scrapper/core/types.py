"""
Shared data types for the WebOSScrapper pipeline.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrajectoryAction:
    """A single planned action within a trajectory."""
    action_type: str  # "click", "double_click", "right_click", "type", "key", "drag"
    target_description: str = ""  # Human-readable description of what to target
    target_role: Optional[str] = None  # Expected ARIA role
    target_name: Optional[str] = None  # Expected element name/label
    input_text: Optional[str] = None  # Text to type (for "type" actions)
    key_combo: Optional[str] = None  # Key combo (for "key" actions)
    drag_offset_x: int = 0  # Horizontal drag distance
    drag_offset_y: int = 0  # Vertical drag distance
    wait_ms: int = 2000  # Extra wait after this action
    description: str = ""  # What this step accomplishes


@dataclass
class TrajectoryPlan:
    """A complete planned trajectory with multiple steps."""
    trajectory_id: str
    name: str
    description: str
    actions: list = field(default_factory=list)  # list[TrajectoryAction]
    reset_method: str = "reload"  # "reload" or "close_all"


@dataclass
class TrajectoryStepResult:
    """Result of executing a single trajectory step."""
    step_index: int
    action_type: str
    pre_screenshot: str
    pre_axtree: str
    interacted_element: dict
    post_screenshot: str
    post_axtree: str
    action_description: str
    diff_text: str = ""
    is_navigation: bool = False
    timestamp: float = 0.0
    error: str = ""
    exploration: Optional[dict] = None

    def to_dict(self) -> dict:
        d = {
            "step_index": self.step_index,
            "action_type": self.action_type,
            "pre_screenshot": self.pre_screenshot,
            "pre_axtree": self.pre_axtree,
            "interacted_element": self.interacted_element,
            "post_screenshot": self.post_screenshot,
            "post_axtree": self.post_axtree,
            "action_description": self.action_description,
            "diff_text": self.diff_text,
            "is_navigation": self.is_navigation,
            "timestamp": self.timestamp,
        }
        if self.error:
            d["error"] = self.error
        if self.exploration:
            d["exploration"] = self.exploration
        return d
