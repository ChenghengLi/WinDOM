"""
DOM & State Capture Engine

Captures page state (screenshots + AXTree) before and after interactions.
Uses Chrome DevTools Protocol (CDP) for accessibility tree retrieval.

Supports iframe content capture when browser is launched with security disabled.
"""
import difflib
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, List

from playwright.sync_api import CDPSession, Page, Frame


# ──────────────────────────────────────────────────────────────────────────────
# Browser Launch Args for Full Iframe Access
# ──────────────────────────────────────────────────────────────────────────────

BROWSER_ARGS_IFRAME_ACCESS = [
    "--disable-web-security",              # Disable same-origin policy
    "--disable-site-isolation-trials",     # Disable site isolation
    "--disable-features=IsolateOrigins,site-per-process",  # More isolation disabling
    "--allow-running-insecure-content",    # Allow mixed content
    # Corporate-proxy / restricted-network compatibility
    "--ignore-certificate-errors",         # Accept self-signed / intercepted certs
    "--ignore-certificate-errors-spki-list",
    "--disable-background-networking",     # Prevent background DNS pre-fetches failing
    "--no-sandbox",                        # Required when OS-level sandboxing is restricted
    "--disable-setuid-sandbox",
]


# ──────────────────────────────────────────────────────────────────────────────
# Roles that indicate interactable elements
# ──────────────────────────────────────────────────────────────────────────────

INTERACTABLE_ROLES = {
    "button", "link", "menuitem", "checkbox", "radio",
    "tab", "switch", "textbox", "combobox", "option",
    "treeitem", "listitem", "menuitemcheckbox", "menuitemradio",
    "searchbox", "slider", "spinbutton", "menubar", "img",
}


# ──────────────────────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class InteractableElement:
    """Represents an interactable UI element."""
    role: str
    name: str
    description: str
    bbox: Optional[dict] = None
    node_path: str = ""
    backend_node_id: Optional[int] = None

    def to_dict(self):
        return {
            "role": self.role,
            "name": self.name,
            "description": self.description,
            "bbox": self.bbox,
            "node_path": self.node_path,
        }


@dataclass
class StateSnapshot:
    """Complete snapshot of page state at a point in time."""
    screenshot_path: str
    axtree_text: str
    axtree_dict: dict
    interactable_elements: list  # list[InteractableElement]
    url: str
    timestamp: float = 0.0

    def to_dict(self):
        return {
            "screenshot_path": self.screenshot_path,
            "axtree_text": self.axtree_text,
            "url": self.url,
            "timestamp": self.timestamp,
            "num_interactable_elements": len(self.interactable_elements),
        }


# ──────────────────────────────────────────────────────────────────────────────
# CDP-Based Accessibility Tree Extraction
# ──────────────────────────────────────────────────────────────────────────────

def _get_cdp_axtree(cdp: CDPSession) -> list[dict]:
    """Get the full accessibility tree via CDP."""
    try:
        result = cdp.send("Accessibility.getFullAXTree")
        return result.get("nodes", [])
    except Exception as e:
        print(f"    ⚠ CDP AXTree failed: {e}")
        return []


def _parse_cdp_node(node: dict) -> dict:
    """Parse a CDP accessibility node into our simplified format."""
    role_info = node.get("role", {})
    name_info = node.get("name", {})
    desc_info = node.get("description", {})

    role = role_info.get("value", "unknown")
    name = name_info.get("value", "")
    description = desc_info.get("value", "")

    props = {}
    for prop in node.get("properties", []):
        prop_name = prop.get("name", "")
        prop_val = prop.get("value", {}).get("value")
        if prop_val is not None:
            props[prop_name] = prop_val

    return {
        "nodeId": node.get("nodeId", ""),
        "role": role,
        "name": name,
        "description": description,
        "ignored": node.get("ignored", False),
        "properties": props,
        "childIds": node.get("childIds", []),
        "backendDOMNodeId": node.get("backendDOMNodeId"),
    }


def _build_tree(nodes: list[dict]) -> dict:
    """Build a tree from flat CDP node list, skipping ignored intermediates."""
    parsed = {n["nodeId"]: _parse_cdp_node(n) for n in nodes}

    root = None
    for node in nodes:
        if not node.get("ignored", False):
            root = parsed[node["nodeId"]]
            break

    if root is None and nodes:
        root = parsed[nodes[0]["nodeId"]]
    if root is None:
        return {"role": "none", "name": "", "children": []}

    def _collect_children(node_dict) -> list[dict]:
        children = []
        for cid in node_dict.get("childIds", []):
            if cid not in parsed:
                continue
            child = parsed[cid]
            if child.get("ignored", False):
                children.extend(_collect_children(child))
            else:
                child["children"] = _collect_children(child)
                children.append(child)
        return children

    root["children"] = _collect_children(root)
    return root


def serialize_axtree(tree: dict, indent: int = 0) -> str:
    """
    Serialize a tree node into text format.

    Example:
        [RootWebArea] "Page Title" focused
          [heading] "Welcome" level=1
          [button] "Sign In"
    """
    lines = []
    role = tree.get("role", "unknown")
    name = tree.get("name", "")
    props = tree.get("properties", {})

    if role in ("none", "generic", "InlineTextBox", "LineBreak"):
        for child in tree.get("children", []):
            lines.append(serialize_axtree(child, indent))
        return "\n".join(filter(None, lines))

    prop_parts = []
    for k in ("focused", "checked", "disabled", "expanded", "selected", "pressed"):
        if k in props:
            v = props[k]
            if v is True:
                prop_parts.append(k)
            elif v is not False and v is not None:
                prop_parts.append(f"{k}={v}")
    if "level" in props:
        prop_parts.append(f"level={props['level']}")

    props_str = " " + " ".join(prop_parts) if prop_parts else ""
    prefix = "  " * indent

    if name:
        lines.append(f'{prefix}[{role}] "{name}"{props_str}')
    else:
        lines.append(f"{prefix}[{role}]{props_str}")

    for child in tree.get("children", []):
        child_text = serialize_axtree(child, indent + 1)
        if child_text:
            lines.append(child_text)

    return "\n".join(lines)


def extract_interactable_elements(
    tree: dict, parent_path: str = ""
) -> list[InteractableElement]:
    """Recursively extract interactable elements from the parsed tree."""
    elements = []
    role = tree.get("role", "").lower()
    name = tree.get("name", "")
    desc = tree.get("description", "")
    path = f"{parent_path}/{role}:{name}" if parent_path else f"{role}:{name}"
    props = tree.get("properties", {})

    if role in INTERACTABLE_ROLES and not props.get("disabled"):
        elements.append(InteractableElement(
            role=role,
            name=name,
            description=desc,
            node_path=path,
            backend_node_id=tree.get("backendDOMNodeId"),
        ))

    for child in tree.get("children", []):
        elements.extend(extract_interactable_elements(child, path))

    return elements


# ──────────────────────────────────────────────────────────────────────────────
# State Capture with Full Iframe Support
# ──────────────────────────────────────────────────────────────────────────────

def _get_frame_axtree_via_js(frame: Frame) -> List[dict]:
    """
    Get accessibility info from a frame using JavaScript evaluation.
    This works even for cross-origin frames when browser security is disabled.
    """
    try:
        # Use Playwright's accessibility snapshot which works across frames
        snapshot = frame.page.accessibility.snapshot(root=frame.locator("body").first if frame != frame.page.main_frame else None)
        if snapshot:
            return [snapshot]
    except Exception:
        pass
    return []


def _capture_frame_elements(frame: Frame, frame_prefix: str = "") -> tuple[str, List[InteractableElement]]:
    """
    Capture interactable elements from a frame using locators.
    Returns (axtree_text, elements).
    """
    axtree_lines = []
    elements = []

    try:
        # Get accessibility snapshot for this frame
        snapshot = frame.page.accessibility.snapshot(root=frame.locator("body").first.element_handle() if frame != frame.page.main_frame else None)

        if snapshot:
            def process_node(node, indent=0):
                role = node.get("role", "")
                name = node.get("name", "")

                if role and role not in ("none", "generic", "InlineTextBox", "LineBreak"):
                    prefix = "  " * indent
                    if name:
                        axtree_lines.append(f'{prefix}[{role}] "{name}"')
                    else:
                        axtree_lines.append(f'{prefix}[{role}]')

                    # Check if interactable
                    if role.lower() in INTERACTABLE_ROLES:
                        elements.append(InteractableElement(
                            role=role.lower(),
                            name=name,
                            description="",
                            node_path=f"{frame_prefix}/{role}:{name}",
                        ))

                for child in node.get("children", []):
                    process_node(child, indent + 1)

            process_node(snapshot)
    except Exception as e:
        axtree_lines.append(f"  [error] Could not capture frame: {e}")

    return "\n".join(axtree_lines), elements


def _capture_iframe_via_locators(page: Page) -> tuple[str, List[InteractableElement]]:
    """
    Capture iframe content using Playwright's frame locators.
    This method works when browser security is disabled.
    """
    iframe_text_parts = []
    iframe_elements = []

    for frame in page.frames:
        if frame == page.main_frame:
            continue

        frame_url = frame.url
        frame_name = frame.name or "unnamed"

        try:
            # Try to access frame content
            # First check if frame is accessible
            try:
                frame.locator("body").wait_for(timeout=1000)
            except Exception:
                iframe_text_parts.append(f'\n[iframe] "{frame_name}" url="{frame_url[:60]}" (not loaded)')
                continue

            # Get all interactable elements from the frame
            iframe_text_parts.append(f'\n--- IFRAME: {frame_name} ({frame_url[:60]}) ---')

            # Use locators to find elements in frame
            roles_to_check = ["button", "link", "textbox", "searchbox", "combobox", "checkbox", "radio"]

            for role in roles_to_check:
                try:
                    locator = frame.get_by_role(role)
                    count = locator.count()
                    for i in range(min(count, 20)):  # Limit to 20 per role
                        try:
                            elem = locator.nth(i)
                            name = elem.get_attribute("aria-label") or elem.inner_text()[:50] or ""
                            name = name.strip().replace("\n", " ")
                            if name:
                                iframe_text_parts.append(f'  [{role}] "{name}"')
                                iframe_elements.append(InteractableElement(
                                    role=role,
                                    name=name,
                                    description=f"iframe:{frame_name}",
                                    node_path=f"iframe:{frame_name}/{role}:{name}",
                                ))
                        except Exception:
                            continue
                except Exception:
                    continue

            # Also try to get links and their text
            try:
                links = frame.locator("a[href]")
                link_count = links.count()
                for i in range(min(link_count, 15)):
                    try:
                        link = links.nth(i)
                        text = link.inner_text()[:50].strip().replace("\n", " ")
                        href = link.get_attribute("href") or ""
                        if text and len(text) > 2:
                            iframe_text_parts.append(f'  [link] "{text}" href="{href[:40]}"')
                            iframe_elements.append(InteractableElement(
                                role="link",
                                name=text,
                                description=f"iframe:{frame_name} href:{href[:40]}",
                                node_path=f"iframe:{frame_name}/link:{text}",
                            ))
                    except Exception:
                        continue
            except Exception:
                pass

        except Exception as e:
            iframe_text_parts.append(f'\n[iframe] "{frame_name}" (error: {str(e)[:50]})')

    return "\n".join(iframe_text_parts), iframe_elements


def capture_state(
    page: Page,
    screenshot_path: str,
    include_iframes: bool = True,
) -> StateSnapshot:
    """
    Capture complete page state: screenshot + AXTree + interactable elements.

    If include_iframes=True, attempts to capture AXTree from all frames
    (including cross-origin iframes like embedded browsers).

    For full iframe access, launch browser with BROWSER_ARGS_IFRAME_ACCESS.
    """
    page.screenshot(path=screenshot_path, full_page=False)

    axtree_text = ""
    axtree_dict = {}
    elements = []

    try:
        # Capture main page AXTree via CDP
        cdp = page.context.new_cdp_session(page)
        try:
            raw_nodes = _get_cdp_axtree(cdp)
        finally:
            try:
                cdp.detach()
            except Exception:
                pass

        if raw_nodes:
            tree = _build_tree(raw_nodes)
            axtree_text = serialize_axtree(tree)
            axtree_dict = tree
            elements = extract_interactable_elements(tree)

        # Capture iframe content using locators (works with disabled security)
        if include_iframes and len(page.frames) > 1:
            iframe_text, iframe_elements = _capture_iframe_via_locators(page)
            if iframe_text:
                axtree_text += "\n\n" + iframe_text
                elements.extend(iframe_elements)

    except Exception as e:
        print(f"    ⚠ State capture AXTree failed: {e}")

    return StateSnapshot(
        screenshot_path=screenshot_path,
        axtree_text=axtree_text,
        axtree_dict=axtree_dict,
        interactable_elements=elements,
        url=page.url,
        timestamp=time.time(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# AXTree Diff Computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_axtree_diff(
    pre_axtree: str,
    post_axtree: str,
    max_lines: int = 250,
) -> tuple[str, bool]:
    """
    Compute line-by-line diff between two AXTrees.
    Returns (diff_text, is_navigation).
    """
    pre_lines = pre_axtree.strip().split("\n")
    post_lines = post_axtree.strip().split("\n")

    diff_lines = list(difflib.unified_diff(
        pre_lines, post_lines,
        fromfile="pre_interaction",
        tofile="post_interaction",
        lineterm="",
    ))

    if len(diff_lines) > 2:
        diff_lines = diff_lines[2:]

    enhanced_lines = []
    for line in diff_lines:
        if line.startswith("@@"):
            continue

        if line.startswith("-"):
            corresponding_add = _find_corresponding_add(line, diff_lines)
            if corresponding_add and _is_attribute_update(line, corresponding_add):
                enhanced_lines.append(
                    f"~ {line[1:].strip()}  →  {corresponding_add[1:].strip()}"
                )
                continue

        enhanced_lines.append(line)

    if len(enhanced_lines) > max_lines:
        enhanced_lines = enhanced_lines[:max_lines]
        enhanced_lines.append(
            f"\n... (truncated, {len(diff_lines) - max_lines} more lines)"
        )

    diff_text = "\n".join(enhanced_lines)
    is_navigation = len(enhanced_lines) > 200

    return diff_text, is_navigation


def _find_corresponding_add(
    remove_line: str, diff_lines: list[str]
) -> Optional[str]:
    """Find an added line corresponding to a removed line."""
    pattern = r'\[(\w+)\]\s*"([^"]*)"'
    match = re.search(pattern, remove_line)
    if not match:
        return None

    role, name = match.groups()
    for line in diff_lines:
        if line.startswith("+"):
            add_match = re.search(pattern, line)
            if add_match and add_match.groups() == (role, name):
                return line
    return None


def _is_attribute_update(remove_line: str, add_line: str) -> bool:
    """Check if two diff lines represent an attribute update."""
    r_content = re.sub(
        r'(focused|checked=\w+|expanded=\w+|selected|pressed=\w+)',
        '', remove_line[1:]
    )
    a_content = re.sub(
        r'(focused|checked=\w+|expanded=\w+|selected|pressed=\w+)',
        '', add_line[1:]
    )
    return difflib.SequenceMatcher(None, r_content, a_content).ratio() > 0.8
