"""Crawler module — browser management, action execution, DOM capture."""
from .browser import OSCrawler
from .dom import StateSnapshot, InteractableElement, capture_state
