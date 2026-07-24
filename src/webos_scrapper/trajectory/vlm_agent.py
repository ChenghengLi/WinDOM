"""
LLM-Driven Trajectory Agent v4 — Objective-Only Online Agent

The agent receives ONLY a high-level objective (e.g. "Search FC Barcelona on
Wikipedia") and autonomously decides EVERY step by reasoning from:
  1. The objective
  2. The current screen state (AXTree + optional screenshot)
  3. Its action history so far

No phases. No step-by-step plan. Just a goal and a screen.

v4 changes over v3:
- Removed EXPLORATION_THEMES (moved to trajectory/objectives.py)
- Removed _get_current_phase(), _current_phase_idx, _phase_start_step
- DECISION_SYSTEM_PROMPT uses {objective} only, no {phase}
- DECISION_USER_PROMPT simplified: no phase check, no wrap_up_text
- _decide_next_action() takes `objective: dict`, not `theme + phase`
- get_next_objective() replaces get_next_theme()
- Robust JSON parsing and retry logic preserved from v3
"""

import base64
import json
import re
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from webos_scrapper.core.types import TrajectoryPlan, TrajectoryAction
try:
    from webos_scrapper.trajectory.objectives import ONLINE_OBJECTIVES
except ImportError:
    # online objective lists pruned (not part of the WinDOM corpus path);
    # llm_agent objective sampling is unavailable without them.
    ONLINE_OBJECTIVES = []


# ──────────────────────────────────────────────────────────────────────────────
# Valid action types and defaults
# ──────────────────────────────────────────────────────────────────────────────

VALID_ACTION_TYPES = {"click", "double_click", "right_click", "type", "key", "drag", "hover"}

# Only navigation / simple keys allowed — NO modifier shortcuts (Ctrl, Alt, Shift, Meta)
ALLOWED_KEYS = {
    "Enter", "Escape", "Tab",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
    "Backspace", "Delete", "Home", "End",
    "PageUp", "PageDown", "Space", "F5",
}

DEFAULT_WAIT_MS = {
    "double_click": 3000,
    "click": 1500,
    "right_click": 1500,
    "type": 1000,
    "key": 1000,
    "drag": 2000,
    "hover": 500,
}


# ──────────────────────────────────────────────────────────────────────────────
# Desktop Element Catalog — what's available in the desktop OS
# ──────────────────────────────────────────────────────────────────────────────

DESKTOP_CATALOG = """## Available Desktop Elements

### Taskbar (bottom of screen)
- **Start button** — opens the Start menu with all apps
- **Search bar** ("Type here to search") — search for apps, files
- **Taskbar clock** — shows date & time, click for calendar
- **Running app buttons** — click to switch/restore minimized apps

### Desktop Icons (always visible)
- **My PC** — double-click to open File Explorer
- Other document/folder shortcuts

### Window Controls (top-right of any open window)
- **Maximize** button — toggle fullscreen
- **Minimize** button — send to taskbar
- **Close** (×) button — close the window

### Start Menu Apps (click Start button first)
- **Browser** (Chromium-based) — web browsing with address bar, tabs
- **File Explorer** — browse files, folders, drives
- **Monaco Editor** — code editor with syntax highlighting
- **Terminal** — command-line interface
- **Paint** — drawing application
- **DevTools** — developer tools
- **BoxedWine** — Windows emulator
- **IRC** — chat client
- **Markdown Viewer** — read .md files
- **Photos** — image viewer
- **PDF** — document viewer
- **Video Player** — media player
- **SpaceCadet** — pinball game

### File Explorer Locations
- **My PC** → C: drive → Users → Public (Blog Posts, etc.)
- **Desktop** — shows current desktop files
- **Documents**, **Downloads** folders

### Context Menus (right-click)
- Desktop context menu: Sort by (Name/Size/Type/Date), New Folder, Background settings
- File/folder context menu: properties, open, rename

## BROWSER NAVIGATION GUIDE (when using Browser app)
1. **Opening Browser**: Click Start → click "Browser" menuitem
2. **Using Address Bar**: The address bar is a textbox at the top of the browser window
   - First CLICK on the address bar to focus it
   - Then use TYPE action with the URL (e.g., "https://www.wikipedia.org/")
   - Press Enter key to navigate
3. **Search in Browser**:
   - Click address bar → type search query → press Enter
   - Or look for a search textbox on the page
4. **Navigation buttons**: Click "Back" or "Forward" buttons to navigate history
5. **Tabs**: Look for tab buttons at the top of browser window

## VISIBILITY: What You CAN See

### ALL APPS have FULL VISIBILITY including Browser iframe content:
- **File Explorer** — all folders, files, navigation buttons, window controls
- **Terminal** — command input, output, all buttons
- **Monaco Editor** — code editor, file tabs, all controls
- **Paint** — canvas, tools, colors, all menus
- **Browser App** — address bar, nav buttons, AND webpage content inside iframe!
  - Search boxes, buttons, links on websites like Google or Wikipedia
  - You CAN click links on webpages and interact with web content
  - Iframe elements are marked with "iframe:" prefix in their path
- **Other native apps** — PDF viewer, Photos, Video Player, etc.

### Browser Iframe Interaction — CRITICAL RULES:
The AXTree shows browser content under "--- IFRAME: <url> ---" sections.
Elements INSIDE that section are webpage elements (search boxes, links, buttons on websites).

**Address bar vs. iframe — NEVER CONFUSE THESE:**
| Element | Where | How to target |
|---------|-------|---------------|
| Browser address bar | Browser UI (NOT iframe) | `textbox "Address"` |
| Google search box | Inside Google iframe | `combobox "Search"` |
| Wikipedia search | Inside Wikipedia iframe | `searchbox ""` or `searchbox "Search Wikipedia"` |
| Page links | Inside iframe | `link "link text"` |

**Correct sequence to use the browser:**
1. `click textbox "Address"` → focus browser address bar (this is OUTSIDE iframe)
2. `type textbox "Address"` → type the URL
3. `key Enter` → navigate; wait for page to load
4. `click combobox "Search"` → now click the search box ON the webpage (inside iframe)
5. `type combobox "Search"` → type search query
6. `key Enter` → submit search
7. `click link "Result Title"` → click a result (inside iframe)

**DO NOT:**
- Click the `iframe` element itself — always click elements INSIDE it
- Try Ctrl+L or keyboard shortcuts to focus the address bar — just click textbox "Address"
- Assume the address bar is an iframe element — it is OUTSIDE the iframe

## RECOVERY TIPS (if you feel stuck)
- **Can't find element?** Try clicking Start button to open menu, or press Escape to close popups
- **Nothing happening?** Try clicking on a different window via taskbar, or maximize/minimize current window
- **Lost in folders?** Click "Back" button or double-click "My PC" to reset navigation
- **Menu closed unexpectedly?** Click Start again or right-click desktop for context menu
- **Browser not responding?** Click the browser taskbar button to bring it to focus
- **App seems frozen?** Try clicking Maximize/Restore button, or switch apps via taskbar
- **Can't type?** CLICK the textbox first to focus it, then use TYPE action
"""


# ──────────────────────────────────────────────────────────────────────────────
# Few-Shot Examples — high-quality multi-app trajectories
# ──────────────────────────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = """## Example Trajectories (showing how to reason from objective → actions)

### Objective: "Search FC Barcelona on Wikipedia"
```
Step 1:  click        | button "Start"              | Open Start menu to find Browser
Step 2:  click        | menuitem "Browser"          | Launch the browser app
Step 3:  click        | button "Maximize"           | Maximize browser for better view
Step 4:  click        | textbox "Address"           | Focus address bar to type URL
Step 5:  type         | textbox "Address"           | https://www.wikipedia.org/
Step 6:  key          | Enter                       | Navigate to Wikipedia
Step 7:  click        | searchbox ""                | Click Wikipedia search input (inside iframe)
Step 8:  type         | searchbox ""                | FC Barcelona
Step 9:  key          | Enter                       | Submit search
Step 10: click        | link "FC Barcelona"         | Click the article link (inside iframe)
Step 11: click        | button "Minimize"           | Minimize browser when done
```

### HOW IFRAME ELEMENTS LOOK IN THE AXTREE
When the browser navigates to a webpage, its content appears in the AXTree like this:
```
[button] "Address" (browser nav bar - NOT inside iframe)
[button] "Back"    (browser nav bar - NOT inside iframe)
--- IFRAME: https://www.wikipedia.org ---
  [searchbox] ""              ← Wikipedia search box   → click it, then type query
  [button] "Search"           ← search submit button   → click after typing
  [link] "FC Barcelona"       ← article link           → click to navigate
  [link] "History"            ← article section link   → click to navigate
--- IFRAME: https://www.google.com ---
  [combobox] "Search"         ← Google search bar      → click it, then type query
  [button] "Google Search"    ← search submit          → click after typing
  [link] "Wikipedia"          ← result link            → click to visit
```
RULE: To interact with webpage content (links, search boxes), TARGET the element INSIDE
the iframe section. Use its exact role and name from the AXTree.

### Objective: "Search for Python tutorials on Google"
```
Step 1:  click        | button "Start"              | Open Start menu
Step 2:  click        | menuitem "Browser"          | Launch the browser
Step 3:  click        | button "Maximize"           | Maximize for visibility
Step 4:  click        | textbox "Address"           | Click address bar (NOT inside iframe)
Step 5:  type         | textbox "Address"           | https://www.google.com
Step 6:  key          | Enter                       | Navigate to Google
Step 7:  click        | combobox "Search"           | Click the Google search box (inside iframe)
Step 8:  type         | combobox "Search"           | Python tutorials for beginners
Step 9:  key          | Enter                       | Submit Google search
Step 10: click        | link "Python Tutorial"      | Click first result link (inside iframe)
```
KEY POINT: Step 7 targets `combobox "Search"` which is inside the Google iframe.
Step 4 targets `textbox "Address"` which is the browser's own address bar (NOT iframe).

### Objective: "Write a fibonacci function in Monaco Editor, then run ls in Terminal"
```
Step 1:  click        | button "Start"              | Open Start menu
Step 2:  click        | menuitem "Monaco Editor"    | Launch code editor
Step 3:  click        | button "Maximize"           | Maximize editor window
Step 4:  type         | textbox "Editor content"    | const fib = n => n <= 1 ? n : fib(n-1) + fib(n-2);
Step 5:  click        | button "Minimize"           | Minimize editor
Step 6:  click        | button "Start"              | Open Start menu again
Step 7:  click        | menuitem "Terminal"         | Launch terminal
Step 8:  click        | button "Maximize"           | Maximize terminal
Step 9:  type         | textbox ""                  | ls
Step 10: key          | Enter                       | Run ls command
Step 11: click        | button "Monaco Editor"      | Switch back to editor via taskbar
```

### Objective: "Open File Explorer, navigate to Blog Posts, then check GitHub in Browser"
```
Step 1:  double_click | listitem "My PC"            | Open File Explorer
Step 2:  click        | button "Maximize"           | Maximize window
Step 3:  double_click | button "C:"                 | Navigate to C: drive
Step 4:  double_click | button "Users"              | Open Users folder
Step 5:  double_click | button "Public"             | Open Public folder
Step 6:  double_click | button "Blog Posts"         | Open Blog Posts folder
Step 7:  click        | button "Minimize"           | Minimize File Explorer
Step 8:  click        | button "Start"              | Open Start menu
Step 9:  click        | menuitem "Browser"          | Launch browser
Step 10: click        | textbox "Address"           | Focus address bar (NOT iframe)
Step 11: type         | textbox "Address"           | https://github.com
Step 12: key          | Enter                       | Navigate to GitHub
Step 13: click        | link "github.com/trending"  | Click a trending link (inside iframe)
```

NOTE: Always reason from objective → what do I need NOW?
IFRAME CHEAT SHEET:
  • Address bar → click textbox "Address" (browser nav, NOT iframe)
  • Google search → click combobox "Search" or textbox "Search" (inside iframe)
  • Wikipedia search → click searchbox "" or searchbox "Search Wikipedia" (inside iframe)
  • Click links on pages → click link "link text" (inside iframe)
  • Never try to click an iframe element as a whole — target specific elements INSIDE it
"""


# ──────────────────────────────────────────────────────────────────────────────
# Generic agent intro (fallback when no site config intro is provided)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_INTRO = (
    "You are an autonomous desktop agent in a browser-based Windows-like desktop OS.\n"
    "You complete tasks by taking one action at a time, reasoning from what you see on "
    "screen and your history."
)

# ──────────────────────────────────────────────────────────────────────────────
# Agent Prompts — v4: objective-only, no phases
# ──────────────────────────────────────────────────────────────────────────────

DECISION_SYSTEM_PROMPT = """{intro}

YOUR OBJECTIVE:
{objective}

Think step by step: given my history and the current screen, what is the SINGLE BEST next action to make progress toward my objective?
You do NOT follow a pre-written script. You look at the screen, think about what you need to do next, and act.

{catalog}

## ACTION TYPES AND WHEN TO USE THEM:
- **double_click**: Opening apps (desktop icons), opening folders, opening files. ALWAYS use for launching apps/folders!
- **click**: Clicking buttons (Maximize, Minimize, Close, Back, Forward), menu items, taskbar apps, links
- **right_click**: Opening context menus on desktop background, files, taskbar items
- **type**: Typing text into focused text fields (search bar, editor, terminal, address bar)
- **key**: ONLY for navigation keys: "Enter", "Escape", "Tab", "ArrowDown", "ArrowUp". NO modifier shortcuts!
- **drag**: Moving/repositioning windows by dragging title bars. Specify drag_offset_x and drag_offset_y
- **hover**: Hovering over elements to see tooltips

## ⛔ FORBIDDEN ACTIONS (NEVER DO THESE):
- **NO keyboard shortcuts**: NEVER use Control+C, Control+V, or ANY Ctrl/Alt/Shift+key combo
- **NO copy/paste shortcuts**: If you need text, TYPE it directly using the "type" action
- For the "key" action, ONLY use: Enter, Escape, Tab, ArrowUp, ArrowDown, ArrowLeft, ArrowRight, Backspace, Delete

## HUMAN-LIKE BEHAVIOR RULES:
1. Open the apps you NEED to complete your objective — don't open unnecessary apps
2. Maximize windows to work comfortably
3. Use the taskbar to switch between open apps
4. Navigate step by step — don't try to skip ahead
5. Mix action types: click, double_click, type, key, drag
6. NEVER click the same element twice in a row
7. Close windows when you're done with them
8. When typing in a textbox, CLICK it first to focus, THEN use TYPE

## BROWSER APP — HOW TO USE IT:
The Browser app is a web browser INSIDE the desktop OS.
1. Launch: Click Start → click "Browser" menuitem
2. Navigate: Click address bar textbox → TYPE the URL → press "Enter" key
3. Search on page: Find search boxes in the IFRAME section of AXTree → click → type → Enter
4. Links: Click [link] elements to navigate
5. Back/Forward: Click the Back or Forward button icons

{few_shots}

## ALREADY INTERACTED (DO NOT click these again!):
{visited}

## YOUR ACTION HISTORY:
{history}

## ACTION DIVERSITY CHECK:
Your action type counts: {type_counts}
- A good trajectory uses at least 4 different action types
- If you've mostly clicked, try double_click, type, or drag next!

## ✅ SIGNALING COMPLETION (EARLY EXIT)
If you have **fully completed** the objective and there is nothing left to do, signal done:
{{
  "action_type": "done",
  "reasoning": "Exactly why the objective is now complete",
  "description": "Brief summary of what was accomplished"
}}
Only signal `done` when the task is genuinely finished — NOT when you're stuck or unsure.
Examples of done conditions:
- You searched for something and can see the results / article
- You wrote the requested code in Monaco Editor
- You navigated to the requested folder and can see its contents
- You completed all sub-tasks in a multi-step objective

CRITICAL: Respond with ONLY a valid JSON object, nothing else:
{{
  "reasoning": "What I need to do NOW to progress toward my objective (1 sentence)",
  "action_type": "click|double_click|right_click|type|key|drag|hover|done",
  "target_role": "ARIA role from the AXTree (e.g. button, listitem, textbox, menuitem)",
  "target_name": "Exact name/label from the AXTree",
  "input_text": "text to type (ONLY for type action, null otherwise)",
  "key_combo": "key name (ONLY for key action, null otherwise)",
  "drag_offset_x": 0,
  "drag_offset_y": 0,
  "description": "What this step accomplishes"
}}"""

DECISION_USER_PROMPT = """════════════════════════════════════════════════════
STEP {step} / {max_steps}
════════════════════════════════════════════════════

🖥️ CURRENT SCREEN (AXTree of visible elements):
```
{axtree}
```

🎯 MY OBJECTIVE: {objective}

{diversity_warning}

⚠️ RULES:
- Use DOUBLE_CLICK to open apps and folders (not single click)
- CLICK the address bar / textbox BEFORE typing into it
- After typing a URL or search: use KEY "Enter" to navigate
- NO Ctrl/Alt/Shift shortcuts — only Enter, Escape, Tab, Arrows allowed
- Do NOT click elements you already visited!
- If the objective is FULLY complete, use action_type "done" to finish early

What is the SINGLE BEST next action to make progress toward my objective?
If the objective is already complete, signal done. Otherwise choose the best next action.

Respond with ONLY a JSON object (no markdown, no explanation):"""


# ──────────────────────────────────────────────────────────────────────────────
# Agent Class v4 — objective-only, no phases
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LLMTrajectoryAgent:
    """
    VLM-driven trajectory agent v4.

    Receives only a high-level objective and decides each next action
    autonomously based on current screen state + action history.
    No phases, no step-by-step plans.
    """

    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1024   # 512 was too small — type actions with long text got truncated
    use_vision: bool = False
    max_retries: int = 2

    # Internal state (reset per trajectory)
    _visited_elements: dict = field(default_factory=dict)  # elem_key -> visit count
    _action_history: list = field(default_factory=list)
    _action_type_counts: dict = field(default_factory=dict)
    _consecutive_same_type: int = 0
    _last_action_type: str = ""
    _theme_index: int = 0
    _decision_log: list = field(default_factory=list)
    _consecutive_failures: int = 0
    _last_successful_action: str = ""
    _last_axtree_hash: Optional[int] = None
    _no_change_count: int = 0
    _last_action_key: Optional[tuple] = None
    _objective_completed: bool = False
    _completion_reason: str = ""

    # ── Parse & execution statistics (persisted across all trajectories) ──
    _parse_stats: dict = field(default_factory=lambda: {
        "extract_strategy": {
            "direct_parse": 0, "think_strip": 0, "json_fence": 0,
            "any_fence": 0, "regex_scan": 0, "brace_scan": 0, "all_failed": 0,
        },
        "attempts_total": 0,
        "attempts_success": 0,
        "attempts_failed": 0,
        "steps_total": 0,
        "steps_succeeded": 0,
        "steps_failed": 0,
        "success_on_attempt": {"0": 0, "1": 0, "2": 0},
        "validation_errors": 0,
        "key_rejections": 0,
        "invalid_key": 0,
        "invalid_action_type": 0,
        "fallback_triggered": 0,
        "action_types": {},
    })

    def get_next_objective(self) -> dict:
        """Get the next objective (round-robin with shuffle)."""
        if self._theme_index == 0:
            self._shuffled_objectives = random.sample(ONLINE_OBJECTIVES, len(ONLINE_OBJECTIVES))
        obj = self._shuffled_objectives[self._theme_index % len(self._shuffled_objectives)]
        self._theme_index += 1
        return obj

    # Keep backward-compatible alias
    def get_next_theme(self) -> dict:
        return self.get_next_objective()

    def get_stats(self) -> dict:
        """Return a copy of the accumulated parse/execution statistics."""
        stats = dict(self._parse_stats)
        stats["extract_strategy"] = dict(stats["extract_strategy"])
        stats["success_on_attempt"] = dict(stats["success_on_attempt"])
        stats["action_types"] = dict(stats["action_types"])

        total = stats["attempts_total"]
        if total > 0:
            stats["parse_success_rate"] = round(stats["attempts_success"] / total * 100, 1)
            stats["direct_parse_rate"] = round(
                stats["extract_strategy"]["direct_parse"] / stats["attempts_success"] * 100, 1
            ) if stats["attempts_success"] > 0 else 0.0
            stats["retry_rate"] = round(
                (total - stats["steps_total"]) / stats["steps_total"] * 100, 1
            ) if stats["steps_total"] > 0 else 0.0
        else:
            stats["parse_success_rate"] = 0.0
            stats["direct_parse_rate"] = 0.0
            stats["retry_rate"] = 0.0

        steps = stats["steps_total"]
        stats["step_success_rate"] = round(stats["steps_succeeded"] / steps * 100, 1) if steps else 0.0

        return stats

    def _reset_state(self):
        """Reset per-trajectory tracking state."""
        self._visited_elements = {}  # elem_key -> visit count
        self._action_history = []
        self._action_type_counts = {}
        self._consecutive_same_type = 0
        self._last_action_type = ""
        self._decision_log = []
        self._consecutive_failures = 0
        self._last_successful_action = ""
        self._last_axtree_hash = None
        self._no_change_count = 0
        self._last_action_key = None
        self._objective_completed = False   # set to True when agent signals "done"
        self._completion_reason = ""        # agent's explanation for why it's done

    def _is_action_blocked(self, action: TrajectoryAction) -> tuple:
        """Check if action should be HARD BLOCKED to prevent loops."""
        action_key = (
            action.action_type.lower(),
            (action.target_role or "").lower(),
            (action.target_name or "").lower()[:50],
        )

        if action_key == self._last_action_key:
            return True, f"BLOCKED: Exact repeat of last action ({action.action_type} on {action.target_name})"

        elem_key = f"{action.action_type}:{action.target_role}:{action.target_name}"
        visit_count = self._visited_elements.get(elem_key, 0)
        if visit_count >= 2:
            return True, f"BLOCKED: Element already visited {visit_count} times ({action.target_name})"

        if self._no_change_count >= 2 and action.action_type == self._last_action_type:
            return True, f"BLOCKED: Screen not changing, must use different action type (not {action.action_type})"

        return False, ""

    def _check_screen_changed(self, current_axtree: str) -> bool:
        """Check if screen state changed since last step."""
        current_hash = hash(current_axtree) if current_axtree else None

        if self._last_axtree_hash is None:
            self._last_axtree_hash = current_hash
            return True

        changed = current_hash != self._last_axtree_hash
        self._last_axtree_hash = current_hash

        if not changed:
            self._no_change_count += 1
        else:
            self._no_change_count = 0

        return changed

    def _get_stuck_recovery_hint(self) -> str:
        """Generate recovery hints when the agent seems stuck."""
        hints = []

        if self._consecutive_failures >= 2:
            hints.append("RECOVERY MODE: Previous actions failed. Try a completely different approach!")

        if self._consecutive_same_type >= 2:
            hints.append(f"WARNING: Too many '{self._last_action_type}' in a row. Switch action type!")

        if self._no_change_count >= 1:
            hints.append(f"ALERT: Screen hasn't changed for {self._no_change_count} steps! Try a DIFFERENT element!")

        total_actions = sum(self._action_type_counts.values())
        if total_actions > 5 and len(self._action_type_counts) < 3:
            hints.append("TIP: Use more diverse action types (click, double_click, type, drag, etc.)")

        if self._no_change_count >= 2 or self._consecutive_same_type >= 2:
            alternatives = []
            if self._action_type_counts.get("double_click", 0) < 2:
                alternatives.append("double_click on a desktop icon to open something")
            if self._action_type_counts.get("click", 0) < 2:
                alternatives.append("click the Start button to open the menu")
            if not self._action_type_counts.get("drag"):
                alternatives.append("drag a window to move it")
            if alternatives:
                hints.append(f"TRY: {random.choice(alternatives)}")

        return " | ".join(hints) if hints else ""

    def _get_type_counts_str(self) -> str:
        if not self._action_type_counts:
            return "(none yet)"
        return ", ".join(f"{k}={v}" for k, v in sorted(self._action_type_counts.items()))

    def _get_dominant_type(self) -> tuple:
        if not self._action_type_counts:
            return "", 0
        max_type = max(self._action_type_counts, key=self._action_type_counts.get)
        return max_type, self._action_type_counts[max_type]

    @staticmethod
    def _extract_json(text: str) -> tuple:
        """
        Extract JSON from LLM response with 6 fallback strategies.
        Returns (parsed_dict, strategy_name).
        """
        text = text.strip()

        try:
            return json.loads(text), "direct_parse"
        except json.JSONDecodeError:
            pass

        if "<think>" in text:
            cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            try:
                return json.loads(cleaned), "think_strip"
            except json.JSONDecodeError:
                pass

        json_match = re.search(r"```json\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip()), "json_fence"
            except json.JSONDecodeError:
                pass

        fence_match = re.search(r"```\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if fence_match:
            candidate = fence_match.group(1).strip()
            if candidate.startswith("{"):
                try:
                    return json.loads(candidate), "any_fence"
                except json.JSONDecodeError:
                    pass

        obj_match = re.search(r'\{\s*"reasoning"\s*:\s*"[^"]*".*?\}', text, re.DOTALL)
        if obj_match:
            try:
                return json.loads(obj_match.group(0)), "regex_scan"
            except json.JSONDecodeError:
                pass

        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = text[first_brace:last_brace + 1]
            try:
                return json.loads(candidate), "brace_scan"
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not extract JSON from: {text[:200]}...")

    @staticmethod
    def _validate_action(data: dict) -> TrajectoryAction:
        """Validate and construct a TrajectoryAction from parsed JSON."""
        action_type = data.get("action_type", "").strip().lower()

        type_aliases = {
            "leftclick": "click", "left_click": "click",
            "doubleclick": "double_click", "rightclick": "right_click",
            "right-click": "right_click", "typing": "type",
            "keyboard": "key", "keypress": "key", "key_press": "key",
            "dragging": "drag",
        }
        action_type = type_aliases.get(action_type, action_type)

        if action_type not in VALID_ACTION_TYPES:
            raise ValueError(
                f"Invalid action_type: '{action_type}'. "
                f"Must be one of: {', '.join(sorted(VALID_ACTION_TYPES))}"
            )

        if action_type == "type" and not data.get("input_text"):
            raise ValueError("'type' action requires 'input_text'")
        if action_type == "key" and not data.get("key_combo"):
            raise ValueError("'key' action requires 'key_combo'")

        if action_type == "key":
            combo = data.get("key_combo", "")
            if any(mod in combo for mod in ["Control", "Alt", "Shift", "Meta", "Ctrl"]):
                raise ValueError(
                    f"Keyboard shortcuts are FORBIDDEN: '{combo}'. "
                    f"Only navigation keys allowed: {', '.join(sorted(ALLOWED_KEYS))}"
                )
            if combo not in ALLOWED_KEYS:
                raise ValueError(
                    f"Key '{combo}' not allowed. "
                    f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}"
                )

        target_role = data.get("target_role") or None
        target_name = data.get("target_name") or None
        input_text = data.get("input_text") if action_type == "type" else None
        key_combo = data.get("key_combo") if action_type == "key" else None
        drag_x = int(data.get("drag_offset_x", 0) or 0)
        drag_y = int(data.get("drag_offset_y", 0) or 0)
        description = data.get("description", "VLM-decided action")

        return TrajectoryAction(
            action_type=action_type,
            target_description=description,
            target_role=target_role,
            target_name=target_name,
            input_text=input_text,
            key_combo=key_combo,
            drag_offset_x=drag_x,
            drag_offset_y=drag_y,
            description=description,
            wait_ms=DEFAULT_WAIT_MS.get(action_type, 1500),
        )

    def _decide_next_action(
        self,
        openai_client,
        axtree: str,
        screenshot_path: Optional[str],
        objective: dict,
        step: int,
        max_steps: int,
        site_config: Optional[dict] = None,
    ) -> Optional[TrajectoryAction]:
        """Ask the VLM to decide the next action based on objective + current screen.

        Args:
            site_config: Optional per-site overrides with keys "intro", "catalog",
                         "few_shots". Falls back to the built-in defaults if None.
        """

        visited_str = "\n".join(
            f"  - {v} (x{c})" for v, c in sorted(self._visited_elements.items())
        ) or "  (none yet — first step!)"

        # Build story-like history
        if self._action_history:
            history_lines = []
            for i, h in enumerate(self._action_history):
                action_verb = {
                    "click": "Clicked",
                    "double_click": "Double-clicked (opened)",
                    "right_click": "Right-clicked (context menu)",
                    "type": "Typed text into",
                    "key": "Pressed key",
                    "drag": "Dragged",
                    "hover": "Hovered over",
                }.get(h["action"], h["action"])

                prefix = "→ Started:" if i == 0 else ("→ Just now:" if i == len(self._action_history) - 1 else "→ Then:")
                history_lines.append(
                    f"  {prefix} Step {h['step']}: {action_verb} [{h['target']}] — {h['desc']}"
                )

            apps_opened = sum(1 for h in self._action_history if h["action"] == "double_click")
            history_lines.append(
                f"\n  📊 Summary: {len(self._action_history)} actions done, ~{apps_opened} apps/folders opened"
            )
            history_str = "\n".join(history_lines)
        else:
            history_str = "  (No actions yet — this is your first step!)"

        type_counts_str = self._get_type_counts_str()
        dominant_type, dominant_count = self._get_dominant_type()

        obj_text = objective.get("objective", objective.get("goal", "Explore the desktop"))

        # Use site-specific catalog / few-shots if provided, else fall back to defaults
        intro = site_config.get("intro", DEFAULT_INTRO) if site_config else DEFAULT_INTRO
        catalog = site_config.get("catalog", DESKTOP_CATALOG) if site_config else DESKTOP_CATALOG
        few_shots = site_config.get("few_shots", FEW_SHOT_EXAMPLES) if site_config else FEW_SHOT_EXAMPLES

        # Escape curly braces in dynamic content to prevent .format() crashes
        _esc = lambda s: s.replace("{", "{{").replace("}", "}}")
        system_prompt = DECISION_SYSTEM_PROMPT.format(
            intro=intro,
            objective=_esc(obj_text),
            catalog=catalog,
            few_shots=few_shots,
            visited=_esc(visited_str),
            history=_esc(history_str),
            type_counts=_esc(type_counts_str),
        )

        # Smart AXTree truncation: keep interactive elements + iframe content
        axtree_lines = axtree.split("\n")
        if len(axtree_lines) > 300:
            # Keep first 150 lines (desktop chrome, taskbar) + prioritize
            # interactive elements and iframe sections from the remainder
            head = axtree_lines[:150]
            tail = axtree_lines[150:]
            interactive_roles = {"[button]", "[textbox]", "[searchbox]", "[link]",
                                 "[menuitem]", "[combobox]", "[checkbox]", "[radio]",
                                 "[tab]", "[slider]", "[listitem]"}
            important = [
                line for line in tail
                if any(r in line.lower() for r in interactive_roles)
                or "--- IFRAME" in line
            ]
            # Take up to 150 important lines from the tail
            important = important[:150]
            axtree_truncated = "\n".join(head) + "\n" + "\n".join(important)
            if len(important) < len(tail):
                axtree_truncated += f"\n... ({len(tail) - len(important)} non-interactive lines omitted)"
        else:
            axtree_truncated = axtree

        # Build diversity warning
        if dominant_count > 4:
            diversity_warning = (
                f"⚠ You've used too many '{dominant_type}' actions! "
                f"Switch to a DIFFERENT action type immediately!"
            )
        else:
            diversity_warning = "✓ Good action diversity so far"

        recovery_hint = self._get_stuck_recovery_hint()
        if recovery_hint:
            diversity_warning = f"{diversity_warning}\n{recovery_hint}"

        user_prompt = DECISION_USER_PROMPT.format(
            step=step,
            max_steps=max_steps,
            axtree=_esc(axtree_truncated),
            objective=_esc(obj_text),
            diversity_warning=_esc(diversity_warning),
        )

        messages = [{"role": "system", "content": system_prompt}]

        if screenshot_path and self.use_vision and Path(screenshot_path).exists():
            with open(screenshot_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "low"}},
                    {"type": "text", "text": user_prompt},
                ],
            })
        else:
            messages.append({"role": "user", "content": user_prompt})

        # Retry loop
        self._parse_stats["steps_total"] += 1
        last_error = None
        raw_content = ""

        for attempt in range(self.max_retries + 1):
            self._parse_stats["attempts_total"] += 1
            try:
                response = openai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature + (attempt * 0.1),
                    max_tokens=self.max_tokens,
                )
                raw_content = (response.choices[0].message.content or "").strip()

                self._decision_log.append({
                    "step": step,
                    "attempt": attempt,
                    "raw_response": raw_content[:500],
                    "status": "pending",
                })

                data, strategy = self._extract_json(raw_content)
                self._parse_stats["extract_strategy"][strategy] += 1

                # ── Early-exit: agent signals the objective is complete ──
                if data.get("action_type", "").strip().lower() in ("done", "complete", "finished", "stop", "exit"):
                    self._objective_completed = True
                    self._completion_reason = data.get("reasoning") or data.get("description", "")
                    self._parse_stats["attempts_success"] += 1
                    self._parse_stats["steps_succeeded"] += 1
                    attempt_key = str(min(attempt, 2))
                    self._parse_stats["success_on_attempt"][attempt_key] += 1
                    return None  # signals caller to break the step loop

                action = self._validate_action(data)

                is_blocked, block_reason = self._is_action_blocked(action)
                if is_blocked:
                    self._parse_stats["actions_blocked"] = self._parse_stats.get("actions_blocked", 0) + 1
                    print(f"    🚫 {block_reason}")
                    raise ValueError(block_reason)

                self._decision_log[-1]["status"] = "success"
                self._decision_log[-1]["strategy"] = strategy
                self._decision_log[-1]["parsed_action"] = {
                    "type": action.action_type,
                    "target": action.target_name,
                    "desc": action.description[:60],
                }

                self._parse_stats["attempts_success"] += 1
                self._parse_stats["steps_succeeded"] += 1
                attempt_key = str(min(attempt, 2))
                self._parse_stats["success_on_attempt"][attempt_key] += 1

                at = action.action_type
                self._parse_stats["action_types"][at] = self._parse_stats["action_types"].get(at, 0) + 1

                self._consecutive_failures = 0
                self._last_successful_action = at

                self._last_action_key = (
                    action.action_type.lower(),
                    (action.target_role or "").lower(),
                    (action.target_name or "").lower()[:50],
                )

                return action

            except ValueError as e:
                last_error = e
                self._parse_stats["attempts_failed"] += 1
                err_str = str(e)

                if "Keyboard shortcuts are FORBIDDEN" in err_str:
                    self._parse_stats["key_rejections"] += 1
                elif "not allowed" in err_str and "Key" in err_str:
                    self._parse_stats["invalid_key"] += 1
                elif "Invalid action_type" in err_str:
                    self._parse_stats["invalid_action_type"] += 1
                elif "Could not extract JSON" in err_str:
                    self._parse_stats["extract_strategy"]["all_failed"] += 1
                else:
                    self._parse_stats["validation_errors"] += 1

                if self._decision_log:
                    self._decision_log[-1]["status"] = f"failed: {e}"

                if attempt < self.max_retries:
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Your previous response couldn't be parsed: {e}\n"
                            f"Please respond with ONLY a valid JSON object, no explanation."
                        ),
                    })

            except Exception as e:
                last_error = e
                self._parse_stats["attempts_failed"] += 1
                self._parse_stats["validation_errors"] += 1

                if self._decision_log:
                    self._decision_log[-1]["status"] = f"failed: {e}"

                if attempt < self.max_retries:
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Your previous response couldn't be parsed: {e}\n"
                            f"Please respond with ONLY a valid JSON object, no explanation."
                        ),
                    })

        self._parse_stats["steps_failed"] += 1
        self._consecutive_failures += 1
        print(f"    ⚠ VLM decision failed at step {step} after {self.max_retries + 1} attempts: {last_error}")
        return None

    def generate_trajectory_plan(
        self,
        openai_client,
        axtree_text: str,
        screenshot_path: Optional[str],
        objective: dict,
        max_steps: int = 20,
    ) -> TrajectoryPlan:
        """Generate a full trajectory plan using per-step LLM decisions."""
        self._reset_state()
        actions = []
        current_axtree = axtree_text

        for step_idx in range(max_steps):
            action = self._decide_next_action(
                openai_client=openai_client,
                axtree=current_axtree,
                screenshot_path=screenshot_path if self.use_vision else None,
                objective=objective,
                step=step_idx + 1,
                max_steps=max_steps,
            )

            if action is None:
                break

            actions.append(action)

            visit_key = f"{action.action_type}:{action.target_role}:{action.target_name}"
            self._visited_elements[visit_key] = self._visited_elements.get(visit_key, 0) + 1

            atype = action.action_type
            self._action_type_counts[atype] = self._action_type_counts.get(atype, 0) + 1
            if atype == self._last_action_type:
                self._consecutive_same_type += 1
            else:
                self._consecutive_same_type = 0
            self._last_action_type = atype

            self._action_history.append({
                "step": step_idx + 1,
                "action": atype,
                "target": action.target_name or "",
                "desc": action.description[:50],
            })

        obj_id = objective.get("id", "unknown")
        obj_name = objective.get("name", "Unknown")
        return TrajectoryPlan(
            trajectory_id=f"llm_agent_{obj_id}_{int(time.time())}",
            name=f"LLM Agent: {obj_name}",
            description=objective.get("objective", ""),
            actions=actions,
        )

    def get_decision_log(self) -> list:
        return self._decision_log


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def generate_llm_trajectories(
    openai_client,
    initial_axtree: str,
    initial_screenshot: Optional[str] = None,
    num_trajectories: int = 10,
    max_steps: int = 20,
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    use_vision: bool = False,
) -> list[TrajectoryPlan]:
    """
    Generate N diverse trajectory plans using the objective-only LLM agent.

    Each trajectory gets a different objective from ONLINE_OBJECTIVES.
    """
    agent = LLMTrajectoryAgent(model=model, temperature=temperature, use_vision=use_vision)

    plans = []
    for i in range(num_trajectories):
        objective = agent.get_next_objective()
        print(f"    🤖 Agent generating trajectory {i+1}/{num_trajectories}: {objective['name']}")

        plan = agent.generate_trajectory_plan(
            openai_client=openai_client,
            axtree_text=initial_axtree,
            screenshot_path=initial_screenshot,
            objective=objective,
            max_steps=max_steps,
        )

        if plan.actions:
            plans.append(plan)
            types = {}
            for a in plan.actions:
                types[a.action_type] = types.get(a.action_type, 0) + 1
            type_str = " ".join(f"{k}={v}" for k, v in sorted(types.items()))
            print(f"    ✓ {len(plan.actions)} steps [{type_str}]")
        else:
            print(f"    ✗ No actions generated for: {objective['name']}")

    return plans
