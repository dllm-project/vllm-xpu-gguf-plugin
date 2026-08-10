"""
Utility functions for vllm-xpu-gguf-plugin.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure logging for the plugin."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format=fmt, handlers=handlers)


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(filepath: Path) -> Dict[str, Any]:
    """Load a JSON file, returning empty dict on failure."""
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("Failed to load JSON from %s: %s", filepath, e)
        return {}


def save_json(filepath: Path, data: Dict[str, Any]) -> None:
    """Save data to a JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    logger.debug("Saved JSON to %s (%d entries)", filepath, len(data))


def normalize_model_id(model_id: str) -> str:
    """Normalize a Hugging Face model ID to canonical form.

    Examples:
        'meta-llama/Llama-2-7b-hf' -> 'meta-llama/Llama-2-7b-hf'
        'Meta-Llama-3-8B'           -> 'meta-llama/Meta-Llama-3-8B'
        'Qwen/Qwen2-7B'            -> 'Qwen/Qwen2-7B'
    """
    return model_id.strip()


def parse_model_size(model_id: str) -> Optional[float]:
    """Extract approximate parameter count from model ID.

    Returns None if no size indicator found.
    """
    import re
    matches = re.findall(r'(\d+\.?\d*)[bB]', model_id)
    if matches:
        return float(matches[-1])
    return None


def format_model_size(billions: float) -> str:
    """Format parameter count in human-readable form."""
    if billions >= 1.0:
        return f"{billions:.1f}B"
    return f"{int(billions * 1000)}M"


class LRUCache:
    """Simple LRU cache with TTL support."""

    def __init__(self, maxsize: int = 1024, ttl_seconds: int = 3600):
        self._cache: Dict[str, tuple] = {}
        self._maxsize = maxsize
        self._ttl = ttl_seconds

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache, or None if expired/missing."""
        if key not in self._cache:
            return None
        value, timestamp = self._cache[key]
        if time.time() - timestamp > self._ttl:
            del self._cache[key]
            return None
        # Move to end (most recently used)
        self._cache.move_to_end(key)
        return value

    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (value, time.time())
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, key: str) -> bool:
        return key in self._cache and time.time() - self._cache[key][1] <= self._ttl
