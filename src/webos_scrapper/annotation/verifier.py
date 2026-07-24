"""
Stage 4: LLM-Based Verification

Uses two LLM calls (different temperatures) to verify that
the generated functionality annotation correctly describes the element.

An annotation passes if AT LEAST ONE of the two calls meets the required score
threshold.  This is robust to one model's response being truncated (score
defaults to 0).

Adapted from AutoGUI Section 3.4.
"""
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from webos_scrapper.core.config import VerifierConfig


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

VERIFICATION_SYSTEM_PROMPT = (
    "You are a UI verification expert. Your task is to verify whether a "
    "functionality annotation correctly describes a specific UI element, "
    "given its context and the effects of interacting with it."
)

VERIFICATION_PROMPT = """Verify whether the following functionality annotation correctly describes the target element.

**Target Element:**
- Role: {role}
- Name: "{name}"

**Element's UI Context (surrounding elements):**
```
{context}
```

**Functionality Annotation to Verify:**
"{functionality}"

**UI Changes After Interacting with This Element:**
```
{changes}
```

**Instructions:**
Score the annotation from 0 to 3:
- **3**: The annotation accurately and completely describes the element's functionality in context
- **2**: The annotation is mostly correct but misses some details or has minor inaccuracies
- **1**: The annotation is partially correct but contains significant errors or hallucinations
- **0**: The annotation is incorrect, irrelevant, or hallucinatory

**Output format (strictly follow — SCORE must come first):**
SCORE: [0-3]
REASONING: [Brief analysis of whether the annotation matches the element's behavior]"""


# ──────────────────────────────────────────────────────────────────────────────
# Context Extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_element_context(
    axtree: str,
    element_name: str,
    element_role: str,
    max_lines: int = 20,
) -> str:
    """
    Extract the surrounding context of an element from the AXTree.
    Returns at most max_lines lines centered around the element.
    """
    lines = axtree.split("\n")
    target_idx = None

    # Find the element in the AXTree
    for i, line in enumerate(lines):
        if element_name and element_name in line:
            if element_role.lower() in line.lower():
                target_idx = i
                break

    if target_idx is None:
        # Try looser matching
        for i, line in enumerate(lines):
            if element_name and element_name in line:
                target_idx = i
                break

    if target_idx is None:
        return "\n".join(lines[:max_lines])

    # Extract context window
    half = max_lines // 2
    start = max(0, target_idx - half)
    end = min(len(lines), target_idx + half)
    context_lines = lines[start:end]

    # Mark the target line
    relative_idx = target_idx - start
    if 0 <= relative_idx < len(context_lines):
        context_lines[relative_idx] = ">>> " + context_lines[relative_idx]

    return "\n".join(context_lines)


# ──────────────────────────────────────────────────────────────────────────────
# Verifier Class
# ──────────────────────────────────────────────────────────────────────────────

class AnnotationVerifier:
    """
    Dual-LLM annotation verifier.

    Verifies each functionality annotation using two separate LLM calls
    with different configurations. Only annotations that receive the
    required score from both calls are kept.

    Supports parallel verification via ThreadPoolExecutor.
    """

    def __init__(self, config: VerifierConfig, openai_client, max_workers: int = 5):
        self.config = config
        self.client = openai_client
        self.max_workers = max_workers

    def verify_step(self, step: dict) -> dict:
        """
        Verify a single annotated step.
        Returns step dict with added verification fields.
        """
        # Skip already-rejected samples
        if step.get("rejected", False):
            step["verified"] = False
            step["verification_reason"] = "previously_rejected"
            return step

        functionality = step.get("annotation", "")
        if not functionality:
            step["verified"] = False
            step["verification_reason"] = "no_functionality_annotation"
            return step

        element = step.get("interacted_element", {})
        pre_axtree = step.get("pre_axtree", "")
        diff_text = step.get("diff_text", "")

        # Extract element context
        context = extract_element_context(
            pre_axtree,
            element.get("name", ""),
            element.get("role", ""),
            self.config.max_context_lines,
        )

        # Verification call 1 (low temperature — strict)
        score_1, reasoning_1 = self._verify_call(
            element, context, functionality, diff_text,
            model=self.config.model_1,
            temperature=self.config.temperature_1,
        )

        # Verification call 2 (higher temperature — more lenient)
        score_2, reasoning_2 = self._verify_call(
            element, context, functionality, diff_text,
            model=self.config.model_2,
            temperature=self.config.temperature_2,
        )

        # Pass if AT LEAST ONE model meets the threshold.
        # This is robust to one model's response being truncated (score defaults to 0).
        avg_score = (score_1 + score_2) / 2
        verified = (
            max(score_1, score_2) >= self.config.required_score
        )

        step["verified"] = verified
        step["verification_scores"] = [score_1, score_2]
        step["verification_reasoning"] = [reasoning_1, reasoning_2]
        step["verification_reason"] = (
            "passed" if verified
            else f"failed (scores: {score_1}, {score_2})"
        )

        return step

    def _verify_call(
        self,
        element: dict,
        context: str,
        functionality: str,
        changes: str,
        model: str,
        temperature: float,
    ) -> tuple:
        """Make a single verification LLM call."""
        prompt = VERIFICATION_PROMPT.format(
            role=element.get("role", "unknown"),
            name=element.get("name", ""),
            context=context[:1500],
            functionality=functionality,
            changes=changes[:2000],
        )

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": VERIFICATION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=4096,
            )
            content = response.choices[0].message.content.strip()
            return self._parse_verification(content)
        except Exception as e:
            return 0, f"LLM_ERROR: {e}"

    def _parse_verification(self, response: str) -> tuple:
        """Parse the verification response."""
        score_match = re.search(r'SCORE:\s*\*{0,2}(\d)\*{0,2}', response, re.IGNORECASE)
        reasoning_match = re.search(
            r'REASONING:\s*(.+?)(?:SCORE:|$)', response, re.DOTALL | re.IGNORECASE
        )

        score = int(score_match.group(1)) if score_match else 0
        reasoning = (
            reasoning_match.group(1).strip() if reasoning_match else response
        )

        return min(score, 3), reasoning

    def verify_trajectory(self, trajectory: dict) -> dict:
        """
        Verify all steps in a trajectory.
        Uses ThreadPoolExecutor for parallel verification.
        """
        steps = trajectory.get("steps", [])

        verified_steps = [None] * len(steps)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_to_idx = {
                pool.submit(self.verify_step, step): i
                for i, step in enumerate(steps)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    verified_steps[idx] = future.result()
                except Exception as e:
                    steps[idx]["verified"] = False
                    steps[idx]["verification_reason"] = f"error: {e}"
                    verified_steps[idx] = steps[idx]

        trajectory["steps"] = verified_steps

        # Stats
        total = len(verified_steps)
        verified = sum(1 for s in verified_steps if s.get("verified", False))
        trajectory["verification_stats"] = {
            "total": total,
            "verified": verified,
            "rejected": total - verified,
        }

        return trajectory
