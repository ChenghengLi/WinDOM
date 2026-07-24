#!/usr/bin/env python3
"""
Run the WebOSScrapper pipeline from a YAML config file.

Usage:
    python run_from_config.py configs/config_win11react.yml
"""
import sys
import os

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
if sys.platform == "win32" and sys.stdout.encoding != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure src/ is on the path (regardless of CWD)
_here = os.path.dirname(os.path.abspath(__file__))
_src = os.path.join(_here, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
for _mod in list(sys.modules.keys()):
    if _mod.startswith("webos_scrapper"):
        del sys.modules[_mod]

from webos_scrapper.core.config import PipelineConfig
from webos_scrapper.pipeline import run_pipeline

if len(sys.argv) < 2:
    print("Usage: python run_from_config.py <config.yml>")
    print("       python run_from_config.py configs/config_win11react.yml")
    sys.exit(1)

config_path = sys.argv[1]

# If the path doesn't exist, try looking in configs/
if not os.path.exists(config_path):
    alt = os.path.join(_here, "configs", config_path)
    if os.path.exists(alt):
        config_path = alt

print(f"\nLoading config: {config_path}")
config = PipelineConfig.from_yaml(config_path)

# Change working directory to the WebOSScrapper folder so that relative
# output_dir paths in the YAML resolve correctly.
os.chdir(_here)

run_pipeline(config)
