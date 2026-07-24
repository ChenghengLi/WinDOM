"""
Stage 3: LLM-Aided Rejection Filter

Filters out invalid samples using:
1. Rule-based rejection (blank UIs, loading indicators, off-screen elements)
2. LLM-based rejection (scoring predictability of UI changes)
3. Bottom-percentile rejection (discard lowest-scoring samples)

Adapted from AutoGUI Section 3.3.
"""
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from webos_scrapper.core.config import RejectorConfig


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

REJECTION_SYSTEM_PROMPT = (
    "You are a quality assurance expert for UI dataset curation. "
    "Your task is to evaluate whether a UI interaction sample provides "
    "sufficient information to predict the element's functionality."
)

REJECTION_PROMPT = """Evaluate the following UI interaction sample. Score it from 0 to 3 based on three criteria:

**Interacted Element:**
- Role: {role}
- Name: "{name}"

**UI Changes (AXTree Diff):**
```
{diff}
```

**Scoring Criteria:**
1. **Explicitness of Changes (0-1):** Do the changes clearly indicate the element's functionality? Score 1 if changes directly suggest functionality, 0 if vague or irrelevant.
2. **Relevance of Changes (0-1):** Are the modifications significantly related to the element's intended function? Score 1 if highly related, 0 if unrelated.
3. **Predictability of Outcome (0-1):** Is the interaction outcome predictable based on common conventions? Score 1 if highly predictable, 0 if unexpected or counter-intuitive.

**Output format (strictly follow this):**
EXPLICITNESS: [0 or 1]
RELEVANCE: [0 or 1]
PREDICTABILITY: [0 or 1]
TOTAL_SCORE: [sum of above, 0-3]
REASONING: [Brief explanation]"""


# ──────────────────────────────────────────────────────────────────────────────
# Rule-Based Rejection
# ──────────────────────────────────────────────────────────────────────────────

def apply_rule_based_rejection(step: dict, config: RejectorConfig) -> tuple:
    """
    Apply hand-written rules to reject obviously invalid samples.

    Returns:
        (is_valid, reason): Whether the sample passes and the rejection reason
    """
    pre_axtree = step.get("pre_axtree", "")
    post_axtree = step.get("post_axtree", "")
    element = step.get("interacted_element", {})
    bbox = element.get("bbox")

    # Rule 1: Blank UI (AXTree has fewer than min_axtree_nodes)
    pre_node_count = pre_axtree.count("[")
    if pre_node_count < config.min_axtree_nodes:
        return False, "blank_ui_pre"

    post_node_count = post_axtree.count("[")
    if post_node_count < config.min_axtree_nodes:
        return False, "blank_ui_post"

    # Rule 2: Loading indicators in pre-state
    # Only check element roles/names (lines starting with [Role] "Name"),
    # not arbitrary StaticText content which may contain these words naturally.
    loading_roles = {"progressbar", "status", "alert", "log"}
    for line in pre_axtree.split("\n"):
        stripped = line.strip()
        # Extract role from lines like `[ProgressBar] "Loading..."`
        if stripped.startswith("["):
            bracket_end = stripped.find("]")
            if bracket_end > 1:
                role = stripped[1:bracket_end].lower()
                rest = stripped[bracket_end + 1:].strip().strip('"').lower()
                # Check loading keywords only in element names/roles
                # that are likely UI indicators, not in content text
                if role in loading_roles or role == "statictext":
                    # For StaticText, only reject if the ENTIRE text is
                    # a loading phrase (not just contains the word)
                    if role == "statictext":
                        for keyword in config.loading_keywords:
                            if rest == keyword.lower() or rest == f"{keyword.lower()}...":
                                return False, f"loading_indicator: {keyword}"
                    else:
                        for keyword in config.loading_keywords:
                            if keyword.lower() in rest:
                                return False, f"loading_indicator: {keyword}"

    # Rule 3: Element truly off-screen (negative coords)
    # Allow bbox {0,0,0,0} — CSS-selector execution often has a valid click
    # but get_element_info can't resolve the bbox. These steps still have
    # valid screenshots and AXTree diffs for training.
    if bbox:
        x, y = bbox.get("x", 0), bbox.get("y", 0)
        w, h = bbox.get("width", 0), bbox.get("height", 0)
        if x < -10 or y < -10:
            return False, "element_off_screen"

    # Rule 4: No meaningful changes (identical AXTrees)
    # Allow right-clicks and hovers — context menus and tooltips may not
    # appear in the AXTree but are still valid UI interactions with
    # visible changes in screenshots.
    if pre_axtree.strip() == post_axtree.strip():
        action_type = step.get("action_type", "")
        has_annotation = bool(step.get("annotation", ""))
        if action_type not in ("right_click", "hover") and not has_annotation:
            return False, "no_ui_changes"

    # Rule 5: Element name is empty
    # For CSS-selector trajectories, elements are found by CSS class/ID and
    # may lack accessibility names. If the step has an LLM annotation or a
    # meaningful action_description, it's still a valid training sample.
    name = element.get("name", "")
    if not name or len(name.strip()) < 1:
        has_annotation = bool(step.get("annotation", ""))
        has_description = bool(step.get("action_description", "").strip())
        allowed_roles = ("button", "link", "img", "div", "generic")
        if element.get("role", "") not in allowed_roles and not has_annotation and not has_description:
            return False, "empty_element_name"

    return True, "passed"


# ──────────────────────────────────────────────────────────────────────────────
# LLM-Based Rejection
# ──────────────────────────────────────────────────────────────────────────────

class SampleRejector:
    """
    Two-phase sample rejector:
    1. Rule-based filtering for obvious bad cases
    2. LLM-based scoring for subtle quality issues
    3. Bottom-percentile rejection

    Supports parallel LLM scoring via ThreadPoolExecutor.
    """

    def __init__(self, config: RejectorConfig, openai_client, max_workers: int = 5):
        self.config = config
        self.client = openai_client
        self.max_workers = max_workers

    def score_sample(self, step: dict) -> dict:
        """Score a single sample for quality."""
        # Phase 1: Rule-based
        is_valid, reason = apply_rule_based_rejection(step, self.config)
        if not is_valid:
            step["rejection_score"] = 0
            step["rejection_reason"] = f"rule_rejected: {reason}"
            step["rejected"] = True
            return step

        # Phase 2: LLM-based scoring
        element = step.get("interacted_element", {})
        diff_text = step.get("diff_text", "")

        if not diff_text:
            # No diff text — use pre→post AXTree summary as fallback context
            pre = step.get("pre_axtree", "")
            post = step.get("post_axtree", "")
            if pre and post and pre.strip() != post.strip():
                diff_text = f"[No diff available — AXTree changed]\nBefore:\n{pre[:800]}\nAfter:\n{post[:800]}"
            else:
                step["rejection_score"] = 0
                step["rejection_reason"] = "no_diff_and_no_axtree_change"
                step["rejected"] = True
                return step

        score, reasoning = self._llm_score(element, diff_text)
        step["rejection_score"] = score
        step["rejection_reason"] = reasoning
        step["rejected"] = False  # Decided later based on percentile

        return step

    def _llm_score(self, element: dict, diff_text: str) -> tuple:
        """Score a sample using the LLM."""
        prompt = REJECTION_PROMPT.format(
            role=element.get("role", "unknown"),
            name=element.get("name", ""),
            diff=diff_text[:2000],
        )

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": REJECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.temperature,
                max_tokens=512,
            )
            content = response.choices[0].message.content.strip()
            return self._parse_score(content)
        except Exception as e:
            return 1, f"LLM_ERROR: {e}"

    def _parse_score(self, response: str) -> tuple:
        """Parse the LLM scoring response."""
        score_match = re.search(r'TOTAL_SCORE:\s*(\d)', response)
        reasoning_match = re.search(r'REASONING:\s*(.+)', response, re.DOTALL)

        score = int(score_match.group(1)) if score_match else 1
        reasoning = reasoning_match.group(1).strip() if reasoning_match else response

        return min(score, 3), reasoning

    def filter_trajectory(self, trajectory: dict) -> dict:
        """
        Score and filter all steps in a trajectory.
        Uses ThreadPoolExecutor for parallel LLM scoring.
        Applies the bottom-percentile rejection after scoring all samples.
        """
        steps = trajectory.get("steps", [])

        # Parallel scoring
        scored_steps = [None] * len(steps)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_to_idx = {
                pool.submit(self.score_sample, step): i
                for i, step in enumerate(steps)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    scored_steps[idx] = future.result()
                except Exception as e:
                    steps[idx]["rejection_score"] = 0
                    steps[idx]["rejection_reason"] = f"scoring_error: {e}"
                    steps[idx]["rejected"] = True
                    scored_steps[idx] = steps[idx]

        # Get scores for non-rule-rejected samples
        valid_steps = [s for s in scored_steps if not s.get("rejected", False)]

        if valid_steps:
            scores = sorted([s["rejection_score"] for s in valid_steps])
            cutoff_idx = int(len(scores) * self.config.rejection_percentile)
            cutoff_score = scores[cutoff_idx] if cutoff_idx < len(scores) else 0

            # Mark bottom percentile as rejected (strict less-than so that
            # steps AT the cutoff score are kept — avoids wiping everything
            # when all steps happen to have the same score)
            for step in valid_steps:
                if step["rejection_score"] < cutoff_score:
                    step["rejected"] = True
                    step["rejection_reason"] = (
                        f"below_cutoff (score={step['rejection_score']}, "
                        f"cutoff={cutoff_score})"
                    )

        trajectory["steps"] = scored_steps

        # Stats
        total = len(scored_steps)
        rejected = sum(1 for s in scored_steps if s.get("rejected", False))
        trajectory["rejection_stats"] = {
            "total": total,
            "rejected": rejected,
            "kept": total - rejected,
        }

        return trajectory
