"""
LLM-Based Annotation Engine

Annotates trajectory steps and exploration reports with functionality
descriptions using an LLM (OpenAI-compatible API).
"""
import difflib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from webos_scrapper.core.config import AnnotatorConfig


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

ANNOTATION_SYSTEM_PROMPT = """You are an expert UI/UX analyst specializing in desktop operating system interfaces. Your task is to analyze changes in a user interface's accessibility tree (AXTree) before and after an interaction with a specific element, and then describe the functionality of that element.

You should provide:
1. A step-by-step Chain-of-Thought analysis of the UI changes
2. A concise, detailed functionality description of the interacted element

The functionality description should explain WHAT the element does in the context of the OS-like interface."""

STEP_ANNOTATION_PROMPT = """Analyze the following interaction in an OS-like desktop environment:

**Action Performed:** {action_type}
**Action Description:** {action_description}

**Interacted Element:**
- Role: {role}
- Name: "{name}"
- Description: "{description}"

**UI Changes (AXTree Diff):**
```
{diff}
```

**Instructions:**
1. Analyze the UI changes step by step. What windows/panels/menus appeared or disappeared?
2. Based on these changes, determine the contextual functionality of the interacted element.
3. Provide a concise functionality description (1-3 sentences).

**Output format:**
ANALYSIS: [Your step-by-step analysis]
FUNCTIONALITY: [Concise functionality description]"""

NAVIGATION_ANNOTATION_PROMPT = """Analyze the following interaction that caused major UI changes in an OS-like desktop:

**Action Performed:** {action_type}
**Action Description:** {action_description}

**Interacted Element:**
- Role: {role}
- Name: "{name}"

**UI Before Interaction:**
{pre_description}

**UI After Interaction:**
{post_description}

**Instructions:**
1. Compare the OS desktop states before and after the interaction.
2. Determine what window, application, or system change occurred.
3. Provide a concise functionality description (1-3 sentences).

**Output format:**
ANALYSIS: [Your step-by-step analysis]
FUNCTIONALITY: [Concise functionality description]"""

STEP_BATCH_ANNOTATION_PROMPT = """You are an expert UI/UX analyst for OS-like desktop interfaces. Analyze the following UI interactions and describe what each interacted element does.

For each step provide a concise 1-3 sentence functionality description that explains WHAT the element does in the context of the OS interface.

{interactions}

Output ONLY a JSON array in the same order as the steps above:
[
  {{"step": 1, "functionality": "Description..."}},
  {{"step": 2, "functionality": "Description..."}}
]
Output ONLY the JSON — no markdown fences, no extra text."""

EXPLORATION_ANNOTATION_PROMPT = """You are analyzing an OS-like desktop interface. Given the following list of interactive elements currently available on screen, describe what each element likely does.

**Current UI Context:**
{ui_context}

**Elements to Annotate:**
{elements_list}

**Instructions:**
For each element, provide a 1-sentence description of its likely functionality in the context of this OS interface.

**Output format (JSON array):**
[
  {{"element": "Button: Start", "functionality": "Opens the Start menu..."}},
  {{"element": "Button: Close", "functionality": "Closes the current window..."}}
]"""

UI_DESCRIPTION_PROMPT = """Briefly describe the following OS-like desktop UI based on its accessibility tree. Focus on visible windows, desktop icons, taskbar elements, and current state. Keep it under 150 words.

**Accessibility Tree:**
```
{axtree}
```

**Description:**"""


# ──────────────────────────────────────────────────────────────────────────────
# Annotator Class
# ──────────────────────────────────────────────────────────────────────────────

class FunctionalityAnnotator:
    """LLM-based functionality annotator for OS-like web environments."""

    def __init__(self, config: AnnotatorConfig, openai_client):
        self.config = config
        self.client = openai_client

    def annotate_step(self, step: dict) -> dict:
        """
        Annotate a single trajectory step with functionality description.
        """
        pre_axtree = step.get("pre_axtree", "")
        post_axtree = step.get("post_axtree", "")
        element = step.get("interacted_element", {})
        diff_text = step.get("diff_text", "")
        is_navigation = step.get("is_navigation", False)
        action_type = step.get("action_type", "click")
        action_desc = step.get("action_description", "")

        if not pre_axtree or not post_axtree:
            step["annotation"] = ""
            step["analysis"] = "Missing AXTree data"
            return step

        if is_navigation:
            functionality, analysis = self._annotate_navigation(
                element, pre_axtree, post_axtree, action_type, action_desc
            )
        else:
            functionality, analysis = self._annotate_manipulation(
                element, diff_text, action_type, action_desc
            )

        step["annotation"] = functionality
        step["analysis"] = analysis
        return step

    def annotate_steps_batch(self, steps: list[dict]) -> list[dict]:
        """
        Annotate a batch of trajectory steps in a single LLM call.

        Sends all steps together, parses the JSON array response, and writes
        `annotation` + `analysis` back into each step dict.  Falls back to
        individual annotation for any step whose result is missing or empty.
        """
        if not steps:
            return steps
        if len(steps) == 1:
            return [self.annotate_step(steps[0])]

        # Build the combined prompt
        parts = []
        for i, step in enumerate(steps, 1):
            elem = step.get("interacted_element", {})
            action_type = step.get("action_type", "click")
            action_desc = step.get("action_description", "")
            role = elem.get("role", "unknown")
            name = elem.get("name", "")
            desc = elem.get("description", "")
            is_nav = step.get("is_navigation", False)
            diff = step.get("diff_text", "")

            if is_nav:
                # For navigation steps, summarise before/after instead of diff
                pre_lines = (step.get("pre_axtree") or "").split("\n")
                post_lines = (step.get("post_axtree") or "").split("\n")
                context = (
                    "PRE-STATE:\n" + "\n".join(pre_lines[:40]) +
                    "\nPOST-STATE:\n" + "\n".join(post_lines[:40])
                )
            else:
                # Truncate diff to keep prompts manageable
                diff_lines = diff.split("\n")
                context = "\n".join(diff_lines[:120])

            parts.append(
                f"--- Step {i} ---\n"
                f"Action: {action_type} | Element: [{role}] \"{name}\"\n"
                f"Description: \"{action_desc}\"\n"
                f"Element detail: \"{desc}\"\n"
                f"{'[Major UI navigation]' if is_nav else ''}\n"
                f"UI Changes:\n{context}"
            )

        prompt = STEP_BATCH_ANNOTATION_PROMPT.format(
            interactions="\n\n".join(parts)
        )
        response = self._call_llm(prompt)

        # Parse JSON response
        functionalities: dict[int, str] = {}
        try:
            # Strip markdown fences if present
            clean = response.strip()
            if clean.startswith("```"):
                clean = re.sub(r"^```[a-z]*\n?", "", clean)
                clean = re.sub(r"\n?```$", "", clean)
            parsed = json.loads(clean)
            for item in parsed:
                idx = item.get("step")
                func = item.get("functionality", "").strip()
                if isinstance(idx, int) and func:
                    functionalities[idx] = func
        except Exception:
            # Fallback: try to extract individual FUNCTIONALITY lines
            for i, step in enumerate(steps, 1):
                m = re.search(
                    rf"[Ss]tep\s*{i}[^\n]*\n.*?FUNCTIONALITY[:\s]+(.+?)(?=---|\Z)",
                    response, re.DOTALL
                )
                if m:
                    functionalities[i] = m.group(1).strip()

        # Write back; fall back to individual call if LLM missed a step
        for i, step in enumerate(steps, 1):
            func = functionalities.get(i, "")
            if func:
                step["annotation"] = func
                step["analysis"] = f"(batch annotated, step {i})"
            else:
                # Individual fallback for this step
                step = self.annotate_step(step)
            steps[i - 1] = step

        return steps

    def _annotate_batch(self, batch: list, ui_context: str) -> dict:
        """Annotate one batch of elements. Returns a name→annotation dict."""
        elements_list = "\n".join([
            f"- [{e.get('role', '?')}] \"{e.get('name', '')}\""
            f" (action: {e.get('action_performed', 'none')})"
            for e in batch
        ])

        prompt = EXPLORATION_ANNOTATION_PROMPT.format(
            ui_context=ui_context,
            elements_list=elements_list,
        )

        response = self._call_llm(prompt)

        name_to_func = {}
        try:
            annotations = json.loads(response)
            for ann in annotations:
                elem_key = ann.get("element", "")
                func = ann.get("functionality", "")
                if func:
                    name_to_func[elem_key.lower()] = func
        except (json.JSONDecodeError, Exception):
            # Fallback: index-based within this batch
            try:
                annotations = json.loads(response)
                for i, ann in enumerate(annotations):
                    if i < len(batch):
                        elem = batch[i]
                        key = f"{elem.get('role','').capitalize()}: {elem.get('name','')}".lower()
                        name_to_func[key] = ann.get("functionality", "")
            except Exception:
                pass

        return name_to_func

    def annotate_exploration(self, exploration: dict, ui_axtree: str) -> dict:
        """
        Annotate all explored elements in an exploration report.

        Elements are split into batches of config.batch_size.
        All batches run in parallel (up to config.max_parallel_batches concurrent LLM calls).
        Annotations are matched back by element name to avoid index-mismatch bugs.
        """
        elements = exploration.get("explored_elements", [])
        if not elements:
            return exploration

        # Get UI context once — reused by all parallel batches
        ui_context = self._describe_ui(ui_axtree)

        batch_size = getattr(self.config, "batch_size", 5)
        max_parallel = getattr(self.config, "max_parallel_batches", 16)

        # Pre-split into batches
        batches = [
            elements[i:i + batch_size]
            for i in range(0, len(elements), batch_size)
        ]

        # Run all batches in parallel
        all_annotations: dict = {}  # name_key → annotation string

        with ThreadPoolExecutor(max_workers=min(max_parallel, len(batches))) as pool:
            future_to_batch = {
                pool.submit(self._annotate_batch, batch, ui_context): batch
                for batch in batches
            }
            for future in as_completed(future_to_batch):
                try:
                    batch_annotations = future.result()
                    all_annotations.update(batch_annotations)
                except Exception:
                    pass

        # Write annotations back to elements by name lookup
        for elem in elements:
            elem_key = f"{elem.get('role','').capitalize()}: {elem.get('name','')}".lower()
            annotation = all_annotations.get(elem_key, "")
            if not annotation:
                # Substring fallback: match any key containing the element name
                name_lower = (elem.get("name") or "").lower()
                if name_lower:
                    for k, v in all_annotations.items():
                        if name_lower in k:
                            annotation = v
                            break
            if annotation:
                elem["annotation"] = annotation

        exploration["explored_elements"] = elements
        return exploration

    def annotate_trajectory(self, trajectory: dict) -> dict:
        """Annotate all steps in a trajectory."""
        annotated_steps = []
        for step in trajectory.get("steps", []):
            annotated_step = self.annotate_step(step)

            # Annotate exploration if present
            if "exploration" in annotated_step and annotated_step["exploration"]:
                annotated_step["exploration"] = self.annotate_exploration(
                    annotated_step["exploration"],
                    step.get("post_axtree", ""),
                )

            annotated_steps.append(annotated_step)

        trajectory["steps"] = annotated_steps
        return trajectory

    # ── Private methods ──────────────────────────────────────────────────

    def _annotate_manipulation(
        self, element: dict, diff_text: str,
        action_type: str, action_desc: str,
    ) -> tuple[str, str]:
        """Annotate a UI manipulation case."""
        prompt = STEP_ANNOTATION_PROMPT.format(
            action_type=action_type,
            action_description=action_desc,
            role=element.get("role", "unknown"),
            name=element.get("name", ""),
            description=element.get("description", ""),
            diff=diff_text[:3000],  # Truncate very long diffs
        )
        response = self._call_llm(prompt)
        return self._parse_response(response)

    def _annotate_navigation(
        self, element: dict, pre_axtree: str, post_axtree: str,
        action_type: str, action_desc: str,
    ) -> tuple[str, str]:
        """Annotate a navigation/major UI change case."""
        pre_desc = self._describe_ui(pre_axtree)
        post_desc = self._describe_ui(post_axtree)

        prompt = NAVIGATION_ANNOTATION_PROMPT.format(
            action_type=action_type,
            action_description=action_desc,
            role=element.get("role", "unknown"),
            name=element.get("name", ""),
            pre_description=pre_desc,
            post_description=post_desc,
        )
        response = self._call_llm(prompt)
        return self._parse_response(response)

    def _describe_ui(self, axtree: str) -> str:
        """Get a brief description of the OS UI from its AXTree."""
        lines = axtree.split("\n")
        if len(lines) > self.config.max_description_lines:
            axtree = "\n".join(lines[:self.config.max_description_lines])
            axtree += f"\n... (truncated, {len(lines) - self.config.max_description_lines} more lines)"

        prompt = UI_DESCRIPTION_PROMPT.format(axtree=axtree)
        return self._call_llm(prompt)

    def _call_llm(self, user_prompt: str) -> str:
        """Call the LLM API."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": ANNOTATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"LLM_ERROR: {e}"

    def _parse_response(self, response: str) -> tuple[str, str]:
        """Parse LLM response to extract functionality and analysis."""
        if response.startswith("LLM_ERROR"):
            return "", response

        functionality = ""
        analysis = ""

        func_match = re.search(
            r'FUNCTIONALITY:\s*(.+?)(?:\n\n|$)', response, re.DOTALL
        )
        analysis_match = re.search(
            r'ANALYSIS:\s*(.+?)(?:FUNCTIONALITY:|$)', response, re.DOTALL
        )

        if func_match:
            functionality = func_match.group(1).strip()
        if analysis_match:
            analysis = analysis_match.group(1).strip()

        if not functionality:
            functionality = response.strip()

        return functionality, analysis
