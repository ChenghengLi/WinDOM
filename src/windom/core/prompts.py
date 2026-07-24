"""System prompts for GUI grounding (student prompt + official SS-Pro evaluator template)."""

GROUNDING_SYSTEM_PROMPT_QWEN = (
    "You are a helpful assistant. The user will give you an instruction, "
    "and you MUST left click on the corresponding UI element via tool call.\n\n"
    "Respond with ONLY a tool call in this exact format:\n"
    "<tool_call>\n"
    '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}\n'
    "</tool_call>\n"
    "where x and y are integers in [0, 1000] "
    "(normalized image coordinates, top-left origin, x first)."
)

# Official ScreenSpot-Pro evaluator system prompt template.
# {sw}, {sh} placeholders for the actual screen resolution (in pixel space).
# Source: likaixin2000/screenspot-pro-gui-grounding/models/qwen3_5.py
OFFICIAL_GROUNDING_SYSTEM_PROMPT_TEMPLATE = (
    "You are a helpful assistant. The user will give you an instruction, "
    "and you MUST left click on the corresponding UI element via tool call. "
    "If you are not sure about where to click, guess a most likely one.\n\n"
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{{"type": "function", "function": {{"name": "computer_use", '
    '"description": "Use a mouse to interact with a computer.\\n* The screen\'s '
    'resolution is {sw}x{sh}.\\n* Make sure to click any buttons, links, icons, '
    'etc with the cursor tip in the center of the element. \\n* You can only use '
    'the left_click action to interact with the computer.", '
    '"parameters": {{"properties": {{"action": {{"description": '
    '"The action to perform. The available actions are:\\n* `left_click`: Click '
    'the left mouse button with coordinate (x, y).", '
    '"enum": ["left_click"], "type": "string"}}, '
    '"coordinate": {{"description": "(x, y): The x (pixels from the left edge) '
    'and y (pixels from the top edge) coordinates to move the mouse to. '
    'Required only by `action=left_click`.", "type": "array"}}, '
    '"required": ["action"], "type": "object"}}}}}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n'
    "</tool_call>"
)


def model_family(model_name: str) -> str:
    """Qwen-only repo — kept for signature compat; always returns 'qwen'."""
    return "qwen"


def grounding_system_prompt(family: str = "qwen") -> str:
    return GROUNDING_SYSTEM_PROMPT_QWEN

