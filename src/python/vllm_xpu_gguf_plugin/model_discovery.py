"""
Hugging Face Model Discovery Engine.

Discovers, indexes, and catalogs GGUF models from Hugging Face using the
Hugging Face Hub API. Supports multiple discovery strategies:
- Full catalog scan (all GGUF models)
- Architecture-filtered search
- Quantization-format filtering
- Incremental updates with caching
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .utils import LRUCache, load_json, save_json, normalize_model_id

logger = logging.getLogger(__name__)


class DiscoveryStrategy(Enum):
    """Strategy for discovering models on Hugging Face."""
    FULL_CATALOG = "full_catalog"
    ARCHITECTURE_FILTERED = "architecture_filtered"
    QUANTIZATION_FILTERED = "quantization_filtered"
    HYBRID = "hybrid"


class ModelStatus(Enum):
    """Status of a discovered model."""
    DISCOVERED = "discovered"
    VERIFIED = "verified"
    COMPATIBLE = "compatible"
    INCOMPATIBLE = "incompatible"
    UNKNOWN = "unknown"


@dataclass
class ModelInfo:
    """Information about a discovered GGUF model."""
    model_id: str
    author: str
    tags: List[str]
    pipeline_tag: Optional[str] = None
    library_name: Optional[str] = None
    created_at: Optional[str] = None
    last_modified: Optional[str] = None
    downloads: int = 0
    likes: int = 0
    size: Optional[int] = None  # in bytes
    sha256: Optional[str] = None
    gguf_metadata: Optional[Dict[str, Any]] = None
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    status: ModelStatus = ModelStatus.DISCOVERED
    compatibility_score: float = 0.0
    xmx_optimized: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelInfo":
        if "status" in d and isinstance(d["status"], str):
            d["status"] = ModelStatus(d["status"])
        return cls(**d)


@dataclass
class DiscoveryResult:
    """Result of a model discovery operation."""
    models: List[ModelInfo] = field(default_factory=list)
    total_found: int = 0
    total_scanned: int = 0
    search_time_seconds: float = 0.0
    strategy: DiscoveryStrategy = DiscoveryStrategy.FULL_CATALOG
    error: Optional[str] = None

    @property
    def compatible_models(self) -> List[ModelInfo]:
        return [m for m in self.models if m.status == ModelStatus.COMPATIBLE]

    @property
    def incompatible_models(self) -> List[ModelInfo]:
        return [m for m in self.models if m.status == ModelStatus.INCOMPATIBLE]

    @property
    def unknown_models(self) -> List[ModelInfo]:
        return [m for m in self.models if m.status == ModelStatus.UNKNOWN]


class HuggingFaceAPIClient:
    """Client for the Hugging Face Hub API for model discovery."""

    BASE_URL = "https://huggingface.co/api"

    def __init__(self, timeout: int = 30, max_results: int = 500):
        self.timeout = timeout
        self.max_results = max_results
        self._session = None

    def _get_session(self):
        if self._session is None:
            try:
                import requests
                self._session = requests.Session()
                self._session.headers.update({
                    "User-Agent": "vllm-xpu-gguf-plugin/0.1.0",
                    "Accept": "application/json",
                })
            except ImportError:
                logger.warning("requests library not available, using urllib fallback")
                self._session = "urllib"
        return self._session

    def search_models(
        self,
        search: str = "gguf",
        sort: str = "lastModified",
        direction: int = -1,
        limit: int = 500,
        filter: Optional[List[str]] = None,
        full: bool = False,
        author: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search Hugging Face for models matching criteria.

        Args:
            search: Search query string.
            sort: Sort field (createdAt, lastModified, downloads, likes, trending).
            direction: Sort direction (-1 descending, 1 ascending).
            limit: Maximum number of results.
            filter: List of filter strings (e.g. ["gguf", "text-generation"]).
            full: Whether to fetch full model metadata.
            author: Filter by author/organization.

        Returns:
            List of model metadata dictionaries.
        """
        session = self._get_session()
        params: Dict[str, Any] = {
            "sort": sort,
            "direction": direction,
            "limit": min(limit, self.max_results),
            "full": str(full).lower(),
        }

        if filter:
            params["filter"] = filter
        if author:
            params["author"] = author

        url = f"{self.BASE_URL}/models"
        try:
            if session == "urllib":
                return self._urllib_search(url, params, search)
            import requests
            resp = session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            models = resp.json()
            if search:
                search_lower = search.lower()
                models = [m for m in models if search_lower in m.get("id", "").lower()]
            return models
        except Exception as e:
            logger.error("HF API search failed: %s", e)
            return []

    def get_model_details(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed metadata for a specific model."""
        session = self._get_session()
        url = f"{self.BASE_URL}/models/{model_id}"
        try:
            if session == "urllib":
                return self._urllib_get(url)
            import requests
            resp = session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Failed to get model details for %s: %s", model_id, e)
            return None

    def get_model_tags(self, model_id: str) -> List[str]:
        """Get tags for a specific model."""
        details = self.get_model_details(model_id)
        if details:
            return details.get("tags", [])
        return []

    def get_model_card(self, model_id: str) -> Optional[str]:
        """Get the README/model card content for a model."""
        session = self._get_session()
        url = f"{self.BASE_URL}/models/{model_id}"
        try:
            if session == "urllib":
                return None
            import requests
            resp = session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json().get("cardData", {}).get("readme", "")
        except Exception:
            return None

    def list_model_files(self, model_id: str) -> List[Dict[str, Any]]:
        """List files/siblings for a model."""
        session = self._get_session()
        url = f"{self.BASE_URL}/models/{model_id}/tree/main"
        try:
            if session == "urllib":
                return self._urllib_list_files(url)
            import requests
            resp = session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Failed to list files for %s: %s", model_id, e)
            return []

    def _urllib_search(self, url: str, params: Dict[str, Any], search: str) -> List[Dict[str, Any]]:
        """Fallback search using urllib."""
        import urllib.request
        import urllib.parse
        query = urllib.parse.urlencode(params)
        full_url = f"{url}?{query}"
        req = urllib.request.Request(full_url, headers={"User-Agent": "vllm-xpu-gguf-plugin/0.1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            models = json.loads(resp.read().decode())
        search_lower = search.lower()
        return [m for m in models if search_lower in m.get("id", "").lower()]

    def _urllib_get(self, url: str) -> Optional[Dict[str, Any]]:
        """Fallback get using urllib."""
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "vllm-xpu-gguf-plugin/0.1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def _urllib_list_files(self, url: str) -> List[Dict[str, Any]]:
        """Fallback list files using urllib."""
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "vllm-xpu-gguf-plugin/0.1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())


class ModelDiscovery:
    """
    Main model discovery engine.

    Discovers GGUF models from Hugging Face, indexes them by architecture
    and quantization format, and maintains a local cache for fast lookups.
    """

    def __init__(
        self,
        config=None,
        cache_dir: Optional[Path] = None,
        api_client: Optional[HuggingFaceAPIClient] = None,
    ):
        from .config import PluginConfig
        self.config = config or PluginConfig()
        self.cache_dir = cache_dir or (Path.home() / ".cache" / "vllm-xpu-gguf" / "discovery")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.api = api_client or HuggingFaceAPIClient(
            timeout=self.config.hf_api_timeout,
            max_results=self.config.hf_api_max_results,
        )

        # In-memory caches
        self._model_cache = LRUCache(
            maxsize=self.config.max_models_in_registry,
            ttl_seconds=self.config.discovery_cache_ttl_seconds,
        )
        self._architecture_index: Dict[str, List[str]] = {}
        self._quantization_index: Dict[str, List[str]] = {}
        self._tag_index: Dict[str, List[str]] = {}

        # Persistence
        self._catalog_path = self.cache_dir / "catalog.json"
        self._index_path = self.cache_dir / "index.json"
        self._last_discovery_time: Optional[float] = None

        # Load persisted state
        self._load_state()

    def discover(
        self,
        strategy: DiscoveryStrategy = DiscoveryStrategy.HYBRID,
        architecture: Optional[str] = None,
        quantization: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: Optional[int] = None,
        force_refresh: bool = False,
    ) -> DiscoveryResult:
        """
        Discover GGUF models from Hugging Face.

        Args:
            strategy: Discovery strategy to use.
            architecture: Filter by architecture family (e.g. "llama", "mistral").
            quantization: Filter by quantization format (e.g. "Q4_K_M").
            search_query: Custom search query for HF API.
            limit: Maximum number of models to return.
            force_refresh: Force re-scanning from Hugging Face.

        Returns:
            DiscoveryResult with found models and metadata.
        """
        import time
        start_time = time.time()

        result = DiscoveryResult(strategy=strategy)

        # Determine search parameters
        search_terms = self._build_search_terms(
            strategy=strategy,
            architecture=architecture,
            quantization=quantization,
            custom_query=search_query,
        )

        # Check cache first
        if not force_refresh and self._last_discovery_time:
            elapsed = time.time() - self._last_discovery_time
            if elapsed < self.config.discovery_cache_ttl_seconds:
                cached = self._get_cached_models(architecture, quantization, limit)
                if cached:
                    result.models = cached
                    result.total_found = len(cached)
                    result.total_scanned = len(cached)
                    result.search_time_seconds = time.time() - start_time
                    return result

        # Perform API search
        all_models = []
        for search_term in search_terms:
            models = self.api.search_models(
                search=search_term,
                sort=self.config.hf_api_sort_by,
                limit=limit or self.config.hf_api_max_results,
                filter=["gguf"],
            )
            all_models.extend(models)

        # Deduplicate by model_id
        seen_ids: Set[str] = set()
        unique_models = []
        for m in all_models:
            mid = m.get("id", "")
            if mid and mid not in seen_ids:
                seen_ids.add(mid)
                unique_models.append(m)

        result.total_scanned = len(unique_models)

        # Convert to ModelInfo objects
        for model_data in unique_models:
            model_info = self._parse_model_data(model_data)
            self._model_cache.set(model_info.model_id, model_info)

            # Index by architecture and quantization
            if model_info.architecture:
                self._architecture_index.setdefault(model_info.architecture, []).append(model_info.model_id)
            if model_info.quantization:
                self._quantization_index.setdefault(model_info.quantization, []).append(model_info.model_id)
            for tag in model_info.tags:
                self._tag_index.setdefault(tag, []).append(model_info.model_id)

            result.models.append(model_info)

        result.total_found = len(result.models)
        result.search_time_seconds = time.time() - start_time
        self._last_discovery_time = time.time()

        # Persist state
        self._save_state()

        logger.info(
            "Discovery complete: found %d models in %.2fs (strategy=%s)",
            result.total_found, result.search_time_seconds, strategy.value,
        )
        return result

    def get_model_info(self, model_id: str) -> Optional[ModelInfo]:
        """Get cached info for a specific model."""
        model_id = normalize_model_id(model_id)

        # Check in-memory cache
        cached = self._model_cache.get(model_id)
        if cached:
            return cached

        # Check persisted catalog
        catalog = load_json(self._catalog_path)
        if model_id in catalog:
            model_info = ModelInfo.from_dict(catalog[model_id])
            self._model_cache.set(model_id, model_info)
            return model_info

        # Fetch from HF
        details = self.api.get_model_details(model_id)
        if details:
            model_info = self._parse_model_data(details)
            self._model_cache.set(model_id, model_info)
            return model_info

        return None

    def get_models_by_architecture(self, architecture: str) -> List[ModelInfo]:
        """Get all discovered models for a given architecture."""
        model_ids = self._architecture_index.get(architecture, [])
        models = []
        for mid in model_ids:
            info = self.get_model_info(mid)
            if info:
                models.append(info)
        return models

    def get_models_by_quantization(self, quantization: str) -> List[ModelInfo]:
        """Get all discovered models for a given quantization format."""
        model_ids = self._quantization_index.get(quantization, [])
        models = []
        for mid in model_ids:
            info = self.get_model_info(mid)
            if info:
                models.append(info)
        return models

    def get_architectures(self) -> List[str]:
        """Get list of all discovered architecture families."""
        return sorted(self._architecture_index.keys())

    def get_quantizations(self) -> List[str]:
        """Get list of all discovered quantization formats."""
        return sorted(self._quantization_index.keys())

    def get_popular_models(
        self,
        limit: int = 50,
        architecture: Optional[str] = None,
    ) -> List[ModelInfo]:
        """Get most popular models, optionally filtered by architecture."""
        all_models = list(self._model_cache._cache.values())
        if architecture:
            all_models = [m for m in all_models if m[1].architecture == architecture]

        # Sort by downloads (descending)
        sorted_models = sorted(
            [m[1] for m in all_models],
            key=lambda m: m.downloads,
            reverse=True,
        )
        return sorted_models[:limit]

    def refresh_model(self, model_id: str) -> Optional[ModelInfo]:
        """Force refresh model info from Hugging Face."""
        details = self.api.get_model_details(model_id)
        if details:
            model_info = self._parse_model_data(details)
            self._model_cache.set(model_info.model_id, model_info)
            self._save_state()
            return model_info
        return None

    def clear_cache(self) -> None:
        """Clear all cached discovery data."""
        self._model_cache.clear()
        self._architecture_index.clear()
        self._quantization_index.clear()
        self._tag_index.clear()
        self._last_discovery_time = None
        self._catalog_path.unlink(missing_ok=True)
        self._index_path.unlink(missing_ok=True)
        logger.info("Discovery cache cleared")

    def export_catalog(self, filepath: Path) -> None:
        """Export the full model catalog to a JSON file."""
        catalog = {}
        for key, (model_info, _) in self._model_cache._cache.items():
            catalog[model_info.model_id] = model_info.to_dict()
        save_json(filepath, catalog)
        logger.info("Exported catalog with %d models to %s", len(catalog), filepath)

    def import_catalog(self, filepath: Path) -> int:
        """Import a model catalog from a JSON file. Returns count of imported models."""
        catalog = load_json(filepath)
        count = 0
        for model_id, data in catalog.items():
            model_info = ModelInfo.from_dict(data)
            self._model_cache.set(model_id, model_info)
            if model_info.architecture:
                self._architecture_index.setdefault(model_info.architecture, []).append(model_id)
            if model_info.quantization:
                self._quantization_index.setdefault(model_info.quantization, []).append(model_id)
            count += 1
        self._save_state()
        logger.info("Imported %d models from %s", count, filepath)
        return count

    # --- Private helpers ---

    def _build_search_terms(
        self,
        strategy: DiscoveryStrategy,
        architecture: Optional[str],
        quantization: Optional[str],
        custom_query: Optional[str],
    ) -> List[str]:
        """Build search terms based on strategy and filters."""
        if custom_query:
            return [custom_query]

        if strategy == DiscoveryStrategy.FULL_CATALOG:
            return ["gguf"]

        if strategy == DiscoveryStrategy.ARCHITECTURE_FILTERED and architecture:
            return [f"gguf {architecture}"]

        if strategy == DiscoveryStrategy.QUANTIZATION_FILTERED and quantization:
            return [f"gguf {quantization}"]

        # HYBRID: search by architecture families
        if architecture:
            return [f"gguf {architecture}"]

        # Default hybrid: search common architecture families
        return [
            "gguf llama",
            "gguf mistral",
            "gguf gemma",
            "gguf qwen",
            "gguf phi",
            "gguf falcon",
            "gguf stablelm",
            "gguf dolly",
            "gguf pythia",
            "gguf bloom",
            "gguf deepseek",
            "gguf yi",
            "gguf zephyr",
            "gguf code-llama",
            "gguf tinyllama",
            "gguf olmo",
            "gguf internlm",
            "gguf baichuan",
            "gguf xverse",
            "gguf command-r",
            "gguf mamba",
            "gguf rwkv",
        ]

    def _parse_model_data(self, data: Dict[str, Any]) -> ModelInfo:
        """Parse raw HF API model data into a ModelInfo object."""
        model_id = data.get("id", "")
        tags = data.get("tags", [])
        pipeline_tag = data.get("pipeline_tag")
        library_name = data.get("library_name")
        created_at = data.get("createdAt")
        last_modified = data.get("lastModified")
        downloads = data.get("downloads", 0)
        likes = data.get("likes", 0)
        size = data.get("size", data.get("cardData", {}).get("total_size"))

        # Extract author from model_id
        author = model_id.split("/")[0] if "/" in model_id else ""

        # Detect architecture from tags
        architecture = self._detect_architecture(tags, data)

        # Detect quantization from tags
        quantization = self._detect_quantization(tags)

        # Check compatibility
        status = ModelStatus.UNKNOWN
        compatibility_score = 0.0
        xmx_optimized = False

        if architecture and quantization:
            status = ModelStatus.COMPATIBLE
            compatibility_score = 0.9
            xmx_optimized = True
        elif architecture:
            status = ModelStatus.VERIFIED
            compatibility_score = 0.7

        return ModelInfo(
            model_id=model_id,
            author=author,
            tags=tags,
            pipeline_tag=pipeline_tag,
            library_name=library_name,
            created_at=created_at,
            last_modified=last_modified,
            downloads=downloads,
            likes=likes,
            size=size,
            architecture=architecture,
            quantization=quantization,
            status=status,
            compatibility_score=compatibility_score,
            xmx_optimized=xmx_optimized,
        )

    def _detect_architecture(self, tags: List[str], data: Dict[str, Any]) -> Optional[str]:
        """Detect model architecture from tags and metadata."""
        tag_set = set(t.lower() for t in tags)

        # Direct tag matches
        arch_map = {
            "llama": "llama",
            "llama-2": "llama",
            "llama-3": "llama",
            "llama-3.1": "llama",
            "llama-3.2": "llama",
            "mistral": "mistral",
            "mixtral": "mixtral",
            "gemma": "gemma",
            "gemma-2": "gemma",
            "qwen": "qwen",
            "qwen2": "qwen",
            "qwen2.5": "qwen",
            "phi": "phi",
            "phi-2": "phi",
            "phi-3": "phi",
            "falcon": "falcon",
            "stablelm": "stablelm",
            "dolly": "dolly",
            "pythia": "pythia",
            "bloom": "bloom",
            "gpt-neox": "gpt-neox",
            "deepseek": "deepseek",
            "deepseek-coder": "deepseek",
            "yi": "yi",
            "zephyr": "zephyr",
            "tinyllama": "tinyllama",
            "olmo": "olmo",
            "internlm": "internlm",
            "baichuan": "baichuan",
            "xverse": "xverse",
            "command-r": "command-r",
            "mamba": "mamba",
            "rwkv": "rwkv",
            "jamba": "jamba",
            "code-llama": "codellama",
        }

        for tag in tag_set:
            if tag in arch_map:
                return arch_map[tag]

        # Check model card / config for architecture hints
        card_data = data.get("cardData", {})
        if card_data:
            config = card_data.get("config", {})
            arch_str = config.get("architectures", [""])[0] if config.get("architectures") else ""
            if arch_str:
                return self._normalize_architecture_name(arch_str)

        return None

    def _detect_quantization(self, tags: List[str]) -> Optional[str]:
        """Detect quantization format from model tags."""
        quant_map = {
            "q4_0": "Q4_0",
            "q4_1": "Q4_1",
            "q5_0": "Q5_0",
            "q5_1": "Q5_1",
            "q8_0": "Q8_0",
            "q8_1": "Q8_1",
            "q2_k": "Q2_K",
            "q3_k": "Q3_K",
            "q4_k_m": "Q4_K_M",
            "q4_k_s": "Q4_K_S",
            "q5_k_m": "Q5_K_M",
            "q5_k_s": "Q5_K_S",
            "q6_k": "Q6_K",
            "iq2_xxs": "IQ2_XXS",
            "iq2_xs": "IQ2_XS",
            "iq3_xxs": "IQ3_XXS",
            "iq4_nl": "IQ4_NL",
            "iq4_xs": "IQ4_XS",
            "fp8": "FP8_E4M3",
            "fp8_e4m3": "FP8_E4M3",
            "fp8_e5m2": "FP8_E5M2",
            "fp4": "FP4_E2M1",
        }

        tag_set = set(t.lower() for t in tags)
        for tag in tag_set:
            if tag in quant_map:
                return quant_map[tag]

        return None

    def _normalize_architecture_name(self, name: str) -> str:
        """Normalize architecture names from config files."""
        name_lower = name.lower()
        if "llama" in name_lower:
            return "llama"
        if "mistral" in name_lower:
            return "mistral"
        if "mixtral" in name_lower:
            return "mixtral"
        if "gemma" in name_lower:
            return "gemma"
        if "qwen" in name_lower:
            return "qwen"
        if "phi" in name_lower:
            return "phi"
        if "falcon" in name_lower:
            return "falcon"
        if "stablelm" in name_lower:
            return "stablelm"
        if "dolly" in name_lower:
            return "dolly"
        if "pythia" in name_lower:
            return "pythia"
        if "bloom" in name_lower:
            return "bloom"
        if "gptneox" in name_lower or "gpt_neox" in name_lower:
            return "gpt-neox"
        if "deepseek" in name_lower:
            return "deepseek"
        if "yi" in name_lower:
            return "yi"
        if "zephyr" in name_lower:
            return "zephyr"
        if "tinyllama" in name_lower:
            return "tinyllama"
        if "olmo" in name_lower:
            return "olmo"
        if "internlm" in name_lower:
            return "internlm"
        if "baichuan" in name_lower:
            return "baichuan"
        if "xverse" in name_lower:
            return "xverse"
        if "command-r" in name_lower or "cohere" in name_lower:
            return "command-r"
        if "mamba" in name_lower:
            return "mamba"
        if "rwkv" in name_lower:
            return "rwkv"
        if "jamba" in name_lower:
            return "jamba"
        if "codellama" in name_lower:
            return "codellama"
        return name_lower

    def _get_cached_models(
        self,
        architecture: Optional[str],
        quantization: Optional[str],
        limit: Optional[int],
    ) -> List[ModelInfo]:
        """Get cached models, optionally filtered."""
        all_models = [m for m, _ in self._model_cache._cache.values()]

        if architecture:
            all_models = [m for m in all_models if m.architecture == architecture]
        if quantization:
            all_models = [m for m in all_models if m.quantization == quantization]

        # Sort by downloads
        all_models.sort(key=lambda m: m.downloads, reverse=True)

        if limit:
            all_models = all_models[:limit]

        return all_models

    def _save_state(self) -> None:
        """Persist discovery state to disk."""
        # Save catalog
        catalog = {}
        for key, (model_info, _) in self._model_cache._cache.items():
            catalog[model_info.model_id] = model_info.to_dict()
        save_json(self._catalog_path, catalog)

        # Save indexes
        index_data = {
            "architecture_index": self._architecture_index,
            "quantization_index": self._quantization_index,
            "tag_index": self._tag_index,
            "last_discovery_time": self._last_discovery_time,
        }
        save_json(self._index_path, index_data)

    def _load_state(self) -> None:
        """Load persisted discovery state from disk."""
        catalog = load_json(self._catalog_path)
        for model_id, data in catalog.items():
            model_info = ModelInfo.from_dict(data)
            self._model_cache.set(model_id, model_info)
            if model_info.architecture:
                self._architecture_index.setdefault(model_info.architecture, []).append(model_id)
            if model_info.quantization:
                self._quantization_index.setdefault(model_info.quantization, []).append(model_id)
            for tag in model_info.tags:
                self._tag_index.setdefault(tag, []).append(model_id)

        index_data = load_json(self._index_path)
        if index_data:
            self._architecture_index.update(index_data.get("architecture_index", {}))
            self._quantization_index.update(index_data.get("quantization_index", {}))
            self._tag_index.update(index_data.get("tag_index", {}))
            self._last_discovery_time = index_data.get("last_discovery_time")
