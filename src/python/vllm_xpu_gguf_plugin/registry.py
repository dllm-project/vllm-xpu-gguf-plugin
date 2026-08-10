"""
Model registry for vllm-xpu-gguf-plugin.

Maintains a persistent registry of known models with their compatibility
status, supported quantizations, and optimal kernel configurations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .utils import load_json, save_json, normalize_model_id

logger = logging.getLogger(__name__)


@dataclass
class RegistryEntry:
    """A single entry in the model registry."""
    model_id: str
    architecture: str
    quantization: str
    compatibility: str  # "full", "partial", "experimental", "unknown"
    xmx_optimized: bool = True
    recommended_kernel: Optional[str] = None
    max_context_length: int = 4096
    min_vram_gb: float = 4.0
    notes: str = ""
    last_verified: Optional[str] = None
    test_results: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RegistryEntry":
        return cls(**d)


class ModelRegistry:
    """
    Persistent model registry.

    Stores known models, their compatibility status, and optimal
    kernel configurations. Supports loading from JSON files and
    programmatic updates.
    """

    def __init__(self, registry_path: Optional[Path] = None):
        self.registry_path = registry_path or Path.home() / ".cache" / "vllm-xpu-gguf" / "registry.json"
        self._entries: Dict[str, RegistryEntry] = {}
        self._architecture_index: Dict[str, Set[str]] = {}
        self._quantization_index: Dict[str, Set[str]] = {}
        self._load()

    def add_model(
        self,
        model_id: str,
        architecture: str,
        quantization: str,
        compatibility: str = "full",
        xmx_optimized: bool = True,
        recommended_kernel: Optional[str] = None,
        max_context_length: int = 4096,
        min_vram_gb: float = 4.0,
        notes: str = "",
    ) -> RegistryEntry:
        """Add or update a model in the registry."""
        model_id = normalize_model_id(model_id)
        entry = RegistryEntry(
            model_id=model_id,
            architecture=architecture,
            quantization=quantization,
            compatibility=compatibility,
            xmx_optimized=xmx_optimized,
            recommended_kernel=recommended_kernel,
            max_context_length=max_context_length,
            min_vram_gb=min_vram_gb,
            notes=notes,
        )
        self._entries[model_id] = entry
        self._architecture_index.setdefault(architecture, set()).add(model_id)
        self._quantization_index.setdefault(quantization, set()).add(model_id)
        self._save()
        logger.debug("Added model to registry: %s (%s, %s)", model_id, architecture, quantization)
        return entry

    def remove_model(self, model_id: str) -> bool:
        """Remove a model from the registry."""
        model_id = normalize_model_id(model_id)
        if model_id not in self._entries:
            return False
        entry = self._entries.pop(model_id)
        self._architecture_index.get(entry.architecture, set()).discard(model_id)
        self._quantization_index.get(entry.quantization, set()).discard(model_id)
        self._save()
        return True

    def get_model(self, model_id: str) -> Optional[RegistryEntry]:
        """Get registry entry for a model."""
        return self._entries.get(normalize_model_id(model_id))

    def get_models_by_architecture(self, architecture: str) -> List[RegistryEntry]:
        """Get all models for a given architecture."""
        model_ids = self._architecture_index.get(architecture, set())
        return [self._entries[mid] for mid in model_ids if mid in self._entries]

    def get_models_by_quantization(self, quantization: str) -> List[RegistryEntry]:
        """Get all models for a given quantization format."""
        model_ids = self._quantization_index.get(quantization, set())
        return [self._entries[mid] for mid in model_ids if mid in self._entries]

    def get_compatible_models(
        self,
        architecture: Optional[str] = None,
        quantization: Optional[str] = None,
        compatibility: Optional[str] = None,
    ) -> List[RegistryEntry]:
        """Get models matching criteria."""
        results = []
        for entry in self._entries.values():
            if architecture and entry.architecture != architecture:
                continue
            if quantization and entry.quantization != quantization:
                continue
            if compatibility and entry.compatibility != compatibility:
                continue
            results.append(entry)
        return results

    def get_architectures(self) -> List[str]:
        """Get all architectures in the registry."""
        return sorted(self._architecture_index.keys())

    def get_quantizations(self) -> List[str]:
        """Get all quantization formats in the registry."""
        return sorted(self._quantization_index.keys())

    def get_statistics(self) -> Dict[str, Any]:
        """Get registry statistics."""
        compat_counts: Dict[str, int] = {}
        for entry in self._entries.values():
            compat_counts[entry.compatibility] = compat_counts.get(entry.compatibility, 0) + 1

        return {
            "total_models": len(self._entries),
            "total_architectures": len(self._architecture_index),
            "total_quantizations": len(self._quantization_index),
            "compatibility_breakdown": compat_counts,
            "xmx_optimized_count": sum(1 for e in self._entries.values() if e.xmx_optimized),
        }

    def update_compatibility(
        self,
        model_id: str,
        compatibility: str,
        notes: Optional[str] = None,
    ) -> bool:
        """Update compatibility status for a model."""
        model_id = normalize_model_id(model_id)
        if model_id not in self._entries:
            return False
        entry = self._entries[model_id]
        entry.compatibility = compatibility
        if notes:
            entry.notes = notes
        entry.last_verified = None  # Will be set on next save
        self._save()
        return True

    def bulk_add(self, entries: List[RegistryEntry]) -> int:
        """Add multiple entries at once. Returns count of added entries."""
        count = 0
        for entry in entries:
            model_id = normalize_model_id(entry.model_id)
            if model_id not in self._entries:
                self._entries[model_id] = entry
                self._architecture_index.setdefault(entry.architecture, set()).add(model_id)
                self._quantization_index.setdefault(entry.quantization, set()).add(model_id)
                count += 1
        if count > 0:
            self._save()
        return count

    def export(self, filepath: Path) -> None:
        """Export registry to a JSON file."""
        data = {
            "entries": {mid: entry.to_dict() for mid, entry in self._entries.items()},
            "statistics": self.get_statistics(),
        }
        save_json(filepath, data)
        logger.info("Exported registry with %d models to %s", len(self._entries), filepath)

    def import_from(self, filepath: Path) -> int:
        """Import registry from a JSON file. Returns count of imported entries."""
        data = load_json(filepath)
        entries_data = data.get("entries", {})
        count = 0
        for model_id, entry_data in entries_data.items():
            entry = RegistryEntry.from_dict(entry_data)
            self._entries[model_id] = entry
            self._architecture_index.setdefault(entry.architecture, set()).add(model_id)
            self._quantization_index.setdefault(entry.quantization, set()).add(model_id)
            count += 1
        self._save()
        logger.info("Imported %d entries from %s", count, filepath)
        return count

    def _load(self) -> None:
        """Load registry from disk."""
        data = load_json(self.registry_path)
        entries_data = data.get("entries", {})
        for model_id, entry_data in entries_data.items():
            entry = RegistryEntry.from_dict(entry_data)
            self._entries[model_id] = entry
            self._architecture_index.setdefault(entry.architecture, set()).add(model_id)
            self._quantization_index.setdefault(entry.quantization, set()).add(model_id)
        logger.debug("Loaded %d entries from registry", len(self._entries))

    def _save(self) -> None:
        """Save registry to disk."""
        data = {
            "entries": {mid: entry.to_dict() for mid, entry in self._entries.items()},
        }
        save_json(self.registry_path, data)
