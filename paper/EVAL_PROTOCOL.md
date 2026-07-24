# Own-Dataset Evaluation Protocol

This document describes how Argus and its baselines are evaluated on the
in-domain own test set, including the exact system prompt, the three
prompt modes used during training, and a worked example from the test set.

## Test set

- **File**: `outputs/dataset_own_clean_v2/splits_git/test.json` (1168 samples)
- **Source**: Chromium-rendered web environment (Win11-React)
- **Per-sample fields**:
  - `image`: relative path to a screenshot PNG
  - `_crisp_prompt`: natural-language click instruction (e.g.
    `'double click "My PC"'`)
  - `elem_text`, `elem_tag`: target element label and HTML tag
  - `bbox`: ground-truth bounding box as `[y1, x1, y2, x2]` in
    normalized 0-1000 coordinates (Gemma convention used by the data
    pipeline)
  - `point`: ground-truth click center as `[y, x]`
  - `platform`, `device`: which UI flavour the screenshot is from
  - `task_type`: `grounding`, `grounding_exploration`, or
    `grounding_bbox_exploration`

The eval harness internally swaps the bbox to `[x1, y1, x2, y2]`
before scoring (since the model emits `[x, y]` coordinates).

## System prompt (verbatim)

The same prompt is used for training and inference. It is folded into
the **user turn** (not a separate system message) for chat-template
robustness across Qwen versions.

```
You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call.

Respond with ONLY a tool call in this exact format:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}
</tool_call>
where x and y are integers in [0, 1000] (normalized image coordinates, top-left origin, x first).
```

Source: `src/windom/core/prompts.py`, `GROUNDING_SYSTEM_PROMPT_QWEN`.

## Three prompt modes

Argus and its baselines use exactly **one** of these three prompt
modes, depending on whether the model is a student (no privileged
information) or a teacher (privileged-information training only).

### Mode A — student / SFT inference  (NO demo, NO hint)

The student receives only the standard prompt with a terse-output
suffix. This is the format used:
1. At **inference** for all student-style models (base 2B, SFT-2B,
   Argus, Argus + self-EMA).
2. At **training** for the SFT baseline (no teacher).
3. As the **non-privileged side** of every distillation step (the
   student's input when computing logits for KL).

**Template (user turn):**

```
{GROUNDING_SYSTEM_PROMPT_QWEN}

{instruction}
Output ONLY the tool call. Do NOT reason, explain, or add anything else.
```

The image goes in as the first content part of the same user turn.

### Mode B — privileged hint mode (teacher input during HARP training)

The teacher additionally sees a **noisy bbox region as text**: the
GT bbox xyxy with each coordinate independently jittered by
±30 (clipped to [0, 1000]). This is **strictly weaker** than leaking
the GT answer — it constrains the answer to a noisy spatial region,
forcing the teacher to do real visual grounding inside that region.

**Template (user turn):**

```
{GROUNDING_SYSTEM_PROMPT_QWEN}

{instruction}
Hint: the target element is approximately in the region [hx1, hy1, hx2, hy2] (xmin, ymin, xmax, ymax).
Now answer with the tool call only:
```

`hx1, hy1, hx2, hy2 = jitter(x1), jitter(y1), jitter(x2), jitter(y2)`
where `jitter(v) = clip(v + Uniform{-30,...,30}, 0, 1000)`.

### Mode C — example mode (privileged GT-leak teacher prompt)

The teacher sees a worked example: the canonical correct tool call
constructed from the GT bbox center, prefixed with a demo banner.
This **leaks the answer**. We use it for ScreenSpot-Pro and
ScreenSpot-v2 evaluation (intentional, by design — see the project
memory note) and as the alternative `--teacher-mode example` during
training.

**Template (user turn):**

```
{GROUNDING_SYSTEM_PROMPT_QWEN}

{instruction}
This is an example for a response to the question:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [cx, cy]}}
</tool_call>
Now answer with the tool call only:
```

`cx = (x1+x2)/2`, `cy = (y1+y2)/2` (GT bbox center).

## Output format and scoring

Models emit a single tool call. The eval parses it with the regex
`<tool_call>\s*(.*?)\s*</tool_call>`, takes the JSON payload, extracts
`arguments.coordinate`, and scores the click point against the GT
bbox using **point-in-bbox**:

```
correct = (x1 <= pred_x <= x2) and (y1 <= pred_y <= y2)
```

A sample with `pred is None` (no parseable tool call) is counted as
incorrect.

## Worked example

We use the **first** sample from the own test set throughout this
section.

**Test sample fields (from `test.json`):**

```json
{
  "image": "images/offline_v2__file_006__step_00_pre.png",
  "_crisp_prompt": "double click \"My PC\"",
  "elem_text": "My PC",
  "bbox": [77, 15, 103, 42],
  "point": [90, 28],
  "platform": "win11react"
}
```

After un-swap to `[x1, y1, x2, y2]`: `[15, 77, 42, 103]`.
Center: `cx = (15+42)/2 = 28`, `cy = (77+103)/2 = 90`.

### Mode A — student inference (what all students see at test time)

```
You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call.

Respond with ONLY a tool call in this exact format:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}
</tool_call>
where x and y are integers in [0, 1000] (normalized image coordinates, top-left origin, x first).

double click "My PC"
Output ONLY the tool call. Do NOT reason, explain, or add anything else.
```

**Expected output:** any tool call whose `[x, y]` falls inside
`[15, 77, 42, 103]`. The canonical "perfect" answer is
`[28, 90]` (the bbox center).

### Mode B — hint mode (teacher's input during HARP training)

With one possible random jitter (each coordinate ±30):

```
You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call.

Respond with ONLY a tool call in this exact format:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}
</tool_call>
where x and y are integers in [0, 1000] (normalized image coordinates, top-left origin, x first).

double click "My PC"
Hint: the target element is approximately in the region [3, 84, 71, 99] (xmin, ymin, xmax, ymax).
Now answer with the tool call only:
```

The teacher must localise *inside* the noisy region. A random
prediction within `[3, 84, 71, 99]` will sometimes land in the true
GT bbox `[15, 77, 42, 103]` (their intersection is non-empty here)
but won't always — the teacher still has to do real visual
grounding. **Empirical keep-rates** in our experiments: 47–65% on
the own dataset depending on teacher size.

### Mode C — example mode (teacher's input, full GT leak)

```
You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call.

Respond with ONLY a tool call in this exact format:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}
</tool_call>
where x and y are integers in [0, 1000] (normalized image coordinates, top-left origin, x first).

double click "My PC"
This is an example for a response to the question:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [28, 90]}}
</tool_call>
Now answer with the tool call only:
```

A reasonable teacher just copies the demo coordinate and is correct
by construction. Keep-rate is near 100%, but the resulting
distillation signal is degenerate (student learns to produce the
copied answer rather than to ground from the image).

## Eval pipeline (per-sample)

```python
# 1. Load
sample = test_json[i]
image  = PIL.open(sample["image"]).convert("RGB")
inst   = sample["_crisp_prompt"] or sample["elem_text"]
gt_xyxy = swap_yx_to_xyxy(sample["bbox"])  # [x1,y1,x2,y2]

# 2. Build mode-A prompt (student inference)
user_text = (f"{GROUNDING_SYSTEM_PROMPT_QWEN}\n\n{inst}\n"
             f"Output ONLY the tool call. Do NOT reason, explain, "
             f"or add anything else.")
messages = [{"role": "user",
             "content": [{"type":"image"}, {"type":"text","text": user_text}]}]
prompt = processor.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)

# 3. Generate
inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=False)
gen = model.generate(**inputs, max_new_tokens=128, do_sample=False)
response = processor.tokenizer.decode(gen[0, inputs.input_ids.shape[1]:],
                                       skip_special_tokens=False)

# 4. Parse + score
pred_xy = parse_tool_call(response)            # [x, y] or None
ok = point_in_bbox(pred_xy, gt_xyxy)           # bool
```

Source: `src/windom/evaluation/own_test.py` for the per-sample loop;
`src/windom/core/` for the prompt and parser.

## Per-model launch commands (own test set, mode A)

```bash
runai submit --name eval-<model-tag>-own-tc -p dlab-lichen \
  -i pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel \
  -g 1 --node-pools h200 --large-shm \
  --existing-pvc claimname=home,path=/home/<user> \
  -e HF_TOKEN=$HF_TOKEN \
  --command -- bash -c "<setup boilerplate> && \
     bash launchers/template_eval_own_test.sh"
```

Concrete checkpoints submitted in this study:

| Model | HF id | Subfolder |
|---|---|---|
| Qwen3.5-VL-2B (zero-shot) | `Qwen/Qwen3.5-2B` | (none) |
| SFT-2B (this work) | `Chengheng/webos-sft-qwen2b` | `final` |
| Argus (HARP, 4B-hint teacher) | `Chengheng/webos-16d-qwen2b-4b-hint` | `final` |
| Argus + self-EMA refine | `Chengheng/webos-16d-qwen2b-self-ema-hint` | `final` |
| Argus + self-distill (vanilla 2B teacher hint) | `Chengheng/webos-16d-qwen2b-self-hint` | `final` |

All evals use **mode A** (student no-demo, no-hint) for the own
test set, since this is the prompt format the deployed model would
see at runtime.
