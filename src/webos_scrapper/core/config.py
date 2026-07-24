
"""
Configuration for the WebOSScrapper pipeline.

Supports loading from environment variables, YAML files, or programmatic construction.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Auto-load .env from project root or current dir
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
    else:
        _env_path2 = Path(__file__).resolve().parent.parent.parent / ".env"
        if _env_path2.exists():
            load_dotenv(_env_path2)
        else:
            load_dotenv()
except ImportError:
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Stage Configs
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CrawlerConfig:
    """Configuration for the OS-aware web crawler (Stage 1)."""
    # Browser settings
    browser: str = "chromium"  # "chromium" or "firefox"
    viewport_width: int = 1280
    viewport_height: int = 720
    headless: bool = True
    timeout_ms: int = 60000

    # OS interaction settings
    page_load_wait_ms: int = 8000
    wait_after_action_ms: int = 2000
    double_click_delay_ms: int = 100
    enable_right_click: bool = True
    enable_double_click: bool = True
    enable_keyboard: bool = True

    # Element interaction
    interactable_roles: list = field(default_factory=lambda: [
        "button", "link", "menuitem", "checkbox", "radio",
        "tab", "switch", "textbox", "combobox", "option",
        "treeitem", "listitem", "menuitemcheckbox", "menuitemradio",
        "searchbox", "slider", "spinbutton", "menubar", "img",
    ])

    # Screenshot format
    screenshot_format: str = "png"

    # Optional auto-login credentials (filled automatically after page load)
    login_username: Optional[str] = None
    login_password: Optional[str] = field(default=None, repr=False)


@dataclass
class TrajectoryConfig:
    """Configuration for trajectory generation."""
    num_trajectories: int = 10
    max_steps_per_trajectory: int = 10
    explore_interval: int = 3
    max_explore_elements: int = 30
    reset_between_trajectories: bool = True
    # Trajectory mode: "css" | "llm_agent"
    #   css        — offline CSS-selector trajectories from JSONL file
    #   llm_agent  — online VLM-driven: screenshot→VLM→action per step
    mode: str = "css"
    # Path to JSONL trajectories file (only used when mode="css")
    trajectories_file: Optional[str] = None
    # LLM agent settings (only used when mode="llm_agent")
    agent_model: str = "gpt-4o-mini"
    agent_temperature: float = 0.7
    agent_use_vision: bool = True


@dataclass
class AnnotatorConfig:
    """Configuration for the LLM step annotator (Stage 2 — trajectory steps)."""
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_tokens: int = 10000
    max_diff_lines: int = 250
    max_description_lines: int = 150
    navigation_diff_threshold: int = 200
    # Steps to group into a single LLM call. Higher = fewer API calls but
    # larger prompts. 1 = one step per call (old behaviour).
    batch_size: int = 8


@dataclass
class ExplorationAnnotatorConfig:
    """Configuration for the LLM exploration annotator (Stage 2 — explored elements).

    Can use a different (cheaper/faster) model than the step annotator since
    exploration annotation is higher-volume but simpler (element descriptions).
    """
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_tokens: int = 10000
    max_description_lines: int = 150
    batch_size: int = 5          # elements per LLM call (lower = more accurate, more calls)
    max_parallel_batches: int = 16  # parallel LLM calls per exploration


@dataclass
class RejectorConfig:
    """Configuration for the rejection filter (Stage 3)."""
    # Rule-based rejection
    min_axtree_nodes: int = 2
    loading_keywords: list = field(default_factory=lambda: [
        "loading", "please wait", "refreshing", "spinner",
        "fetching", "processing", "connecting",
    ])

    # LLM rejection
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    rejection_percentile: float = 0.30  # Discard bottom 30%


@dataclass
class VerifierConfig:
    """Configuration for the dual-LLM verifier (Stage 4)."""
    model_1: str = "gpt-4o-mini"
    model_2: str = "gpt-4o-mini"
    temperature_1: float = 0.1
    temperature_2: float = 0.5
    max_context_lines: int = 20
    required_score: int = 3  # Both must score this to pass


@dataclass
class TaskGeneratorConfig:
    """Configuration for training task generation (Stage 5)."""
    coord_scale: int = 999  # Normalize coordinates to [0, 999]
    include_grounding: bool = True
    include_captioning: bool = True


@dataclass
class ParallelConfig:
    """Configuration for parallel execution."""
    max_browser_agents: int = 3   # Concurrent Playwright browsers for crawling
    max_llm_workers: int = 5      # Concurrent threads for LLM API calls


# ──────────────────────────────────────────────────────────────────────────────
# Master Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """Master configuration for the full pipeline."""
    # Target URL
    url: str = "https://dustinbrett.com/"

    # API settings
    api_key: Optional[str] = None
    api_base_url: Optional[str] = None

    # Sub-configs
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    annotator: AnnotatorConfig = field(default_factory=AnnotatorConfig)
    exploration_annotator: ExplorationAnnotatorConfig = field(default_factory=ExplorationAnnotatorConfig)
    rejector: RejectorConfig = field(default_factory=RejectorConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    task_generator: TaskGeneratorConfig = field(default_factory=TaskGeneratorConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)

    # Output
    output_dir: str = "./dataset"

    # Stage toggles
    skip_annotation: bool = False
    skip_rejection: bool = False
    skip_verification: bool = False
    skip_task_generation: bool = False

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if self.api_base_url is None:
            self.api_base_url = os.environ.get("OPENAI_API_BASE", None)

        # Apply LLM_MODEL env var ONLY when the caller didn't pass an explicit model
        # (i.e., model is still at the class default "gpt-4o-mini").
        # This lets --model CLI flag take priority over the env var.
        env_model = os.environ.get("LLM_MODEL")
        _default = "gpt-4o-mini"
        if env_model:
            if self.annotator.model == _default:
                self.annotator.model = env_model
            if self.exploration_annotator.model == _default:
                self.exploration_annotator.model = env_model
            if self.rejector.model == _default:
                self.rejector.model = env_model
            if self.verifier.model_1 == _default:
                self.verifier.model_1 = env_model
            if self.verifier.model_2 == _default:
                self.verifier.model_2 = env_model
            if self.trajectory.agent_model == _default:
                self.trajectory.agent_model = env_model

    def get_openai_client(self):
        """Create an OpenAI client with the configured settings."""
        from openai import OpenAI
        kwargs = {"api_key": self.api_key}
        if self.api_base_url:
            kwargs["base_url"] = self.api_base_url
        return OpenAI(**kwargs)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """Load configuration from a YAML file."""
        import yaml
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}

        # Build sub-configs from nested dicts
        crawler = CrawlerConfig(**data.get("crawler", {}))
        trajectory = TrajectoryConfig(**data.get("trajectory", {}))
        annotator = AnnotatorConfig(**data.get("annotator", {}))
        exploration_annotator = ExplorationAnnotatorConfig(**data.get("exploration_annotator", {}))
        rejector = RejectorConfig(**data.get("rejector", {}))
        verifier = VerifierConfig(**data.get("verifier", {}))
        task_generator = TaskGeneratorConfig(**data.get("task_generator", {}))
        parallel = ParallelConfig(**data.get("parallel", {}))

        # Top-level fields
        top = {
            k: v for k, v in data.items()
            if k not in (
                "crawler", "trajectory", "annotator", "exploration_annotator",
                "rejector", "verifier", "task_generator", "parallel",
            )
        }

        return cls(
            crawler=crawler,
            trajectory=trajectory,
            annotator=annotator,
            exploration_annotator=exploration_annotator,
            rejector=rejector,
            verifier=verifier,
            task_generator=task_generator,
            parallel=parallel,
            **top,
        )
