"""
WebOSScrapper — OS-like Website Scraping & Trajectory Generation

A modular pipeline for scraping OS-like web environments (win11react),
generating diverse interaction trajectories, and building training datasets
for Vision-Language Models (VLMs) for computer use.

Sub-packages:
    core        — Configuration, shared types, pipeline orchestrator
    crawler     — Browser management, action execution, DOM capture
    trajectory  — Trajectory planning (predefined, library, VLM agent)
    annotation  — LLM-based annotation, rejection, verification
    exploration — Element exploration and interactability testing
"""

__version__ = "2.0.0"
