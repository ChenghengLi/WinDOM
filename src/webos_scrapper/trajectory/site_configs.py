"""
Per-site configuration for the online VLM agent.

Each site config is a dict with:
    name         : str            — display name
    url_patterns : list[str]      — substrings matched against the target URL (lowercase)
    intro        : str            — first paragraph of DECISION_SYSTEM_PROMPT
    catalog      : str            — desktop / app catalog block
    few_shots    : str            — few-shot trajectory examples block
    objectives   : list[dict]     — task objectives for this site

Only win11react is supported in this repository (the other site configs
and their objective lists were pruned — they are not part of the WinDOM path).

Usage:
    from webos_scrapper.trajectory.site_configs import get_site_config
    cfg = get_site_config(config.url)
    # cfg["catalog"], cfg["few_shots"], cfg["objectives"] …
"""

from webos_scrapper.trajectory.vlm_agent import (
    DESKTOP_CATALOG,
    FEW_SHOT_EXAMPLES,
)
try:
    from webos_scrapper.trajectory.objectives import ONLINE_OBJECTIVES
except ImportError:
    # Online objective lists were pruned (not part of the WinDOM corpus path);
    # llm_agent mode queues no objectives without them.
    ONLINE_OBJECTIVES = []


# ──────────────────────────────────────────────────────────────────────────────
# Site Config Definitions
# ──────────────────────────────────────────────────────────────────────────────

WIN11_INTRO = """You are an autonomous desktop agent in a Windows 11 React clone — a browser-based desktop environment at localhost:3000.
You complete tasks by taking one action at a time, reasoning from what you see on screen and your history.
This is a faithful reproduction of the Windows 11 desktop, with a Start menu, taskbar, File Explorer, Notepad, Terminal, and other standard Win11 apps."""

WIN11_CONFIG = {
    "name": "Win11 React",
    "url_patterns": ["localhost:3000", "localhost:5173", "win11"],
    "intro": WIN11_INTRO,
    "catalog": DESKTOP_CATALOG,
    "few_shots": FEW_SHOT_EXAMPLES,
    "objectives": ONLINE_OBJECTIVES,
}

SITE_CONFIGS = [WIN11_CONFIG]


def get_site_config(url: str) -> dict:
    """Return the matching site config for the given URL.

    Falls back to the Win11 React config (the only supported site) if no
    URL pattern matches.

    Args:
        url: The target URL (e.g. "http://localhost:5173/")

    Returns:
        A site config dict with keys: name, intro, catalog, few_shots, objectives
    """
    url_lower = (url or "").lower()
    for cfg in SITE_CONFIGS:
        if any(pat in url_lower for pat in cfg["url_patterns"]):
            return cfg
    return WIN11_CONFIG
