"""
Configuration management for vllm-xpu-gguf-plugin.

Handles loading of configuration from JSON files, environment variables,
and runtime overrides.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


# Default paths
_DEFAULT_CONFIG_DIR = Path(__file__).parent.parent.parent.parent / "configs"
_DEFAULT_REGISTRY_PATH = _DEFAULT_CONFIG_DIR / "model_registry.json"
_DEFAULT_ARCH_MAP_PATH = _DEFAULT_CONFIG_DIR / "architecture_map.json"
_DEFAULT_QUANT_FORMATS_PATH = _DEFAULT_CONFIG_DIR / "quantization_formats.json"


@dataclass
class PluginConfig:
    """Runtime configuration for the vLLM XPU GGUF plugin."""

    # Paths
    config_dir: Path = field(default_factory=lambda: _DEFAULT_CONFIG_DIR)
    registry_path: Path = field(default_factory=lambda: _DEFAULT_REGISTRY_PATH)
    arch_map_path: Path = field(default_factory=lambda: _DEFAULT_ARCH_MAP_PATH)
    quant_formats_path: Path = field(default_factory=lambda: _DEFAULT_QUANT_FORMATS_PATH)

    # Plugin behavior
    auto_discover: bool = True
    cache_discovery_results: bool = True
    discovery_cache_ttl_seconds: int = 3600  # 1 hour
    max_models_in_registry: int = 10000

    # XPU settings
    xpu_device_index: int = 0
    memory_fraction: float = 0.9
    max_model_len: int = 32768
    enable_xmx_optimization: bool = True

    # Kernel settings
    kernel_cache_size: int = 100
    fallback_to_generic_dequant: bool = True
    prefer_direct_matmul: bool = True

    # HF API settings
    hf_api_timeout: int = 30
    hf_api_max_results: int = 500
    hf_api_sort_by: str = "lastModified"
    hf_api_search_filter: str = "gguf"

    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def from_env(cls) -> "PluginConfig":
        """Create config from environment variables with defaults."""
        cfg = cls()
        cfg.xpu_device_index = int(os.getenv("VLLM_XPU_DEVICE_INDEX", "0"))
        cfg.memory_fraction = float(os.getenv("VLLM_XPU_MEMORY_FRACTION", "0.9"))
        cfg.max_model_len = int(os.getenv("VLLM_XPU_MAX_MODEL_LEN", "32768"))
        cfg.auto_discover = os.getenv("VLLM_XPU_AUTO_DISCOVER", "true").lower() == "true"
        cfg.log_level = os.getenv("VLLM_XPU_LOG_LEVEL", "INFO")
        cfg.hf_api_timeout = int(os.getenv("VLLM_XPU_HF_API_TIMEOUT", "30"))
        cfg.hf_api_max_results = int(os.getenv("VLLM_XPU_HF_API_MAX_RESULTS", "500"))
        cfg.hf_api_sort_by = os.getenv("VLLM_XPU_HF_API_SORT_BY", "lastModified")
        cfg.hf_api_search_filter = os.getenv("VLLM_XPU_HF_API_SEARCH_FILTER", "gguf")
        return cfg

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PluginConfig":
        """Create config from a dictionary (e.g. loaded from JSON)."""
        known_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known_keys}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config to dictionary."""
        from dataclasses import asdict
        return asdict(self)
