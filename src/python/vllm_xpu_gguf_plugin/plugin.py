"""
vLLM plugin registration hooks for vllm-xpu-gguf-plugin.

Provides the entry point for registering this plugin with vLLM's
plugin system, enabling GGUF model loading on Intel XPU hardware.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def register_plugin() -> None:
    """
    Register the vllm-xpu-gguf-plugin with vLLM.

    This function is called by vLLM's plugin system to set up:
    1. GGUF weight loader registration
    2. XPU device capability registration
    3. Model compatibility hooks
    4. Kernel selection hooks
    """
    try:
        from .weight_loader import GGUFWeightLoader
        from .xpu_detector import XPUDetector
        from .kernel_selector import KernelSelector
        from .tensor_mapper import TensorMapper
        from .architecture import ArchitectureMapper
        from .quantization import QuantizationDetector
        from .registry import ModelRegistry
        from .model_discovery import ModelDiscovery
        from .config import PluginConfig

        logger.info("Initializing vllm-xpu-gguf-plugin...")

        # Load configuration
        config = PluginConfig.from_env()

        # Initialize core components
        xpu_detector = XPUDetector(device_index=config.xpu.device_index)
        kernel_selector = KernelSelector()
        tensor_mapper = TensorMapper()
        arch_mapper = ArchitectureMapper()
        quant_detector = QuantizationDetector()
        model_registry = ModelRegistry(config.paths.registry)
        model_discovery = ModelDiscovery(
            config=config,
            architecture_mapper=arch_mapper,
            quantization_detector=quant_detector,
            model_registry=model_registry,
        )

        # Create weight loader instance
        weight_loader = GGUFWeightLoader(
            xpu_detector=xpu_detector,
            kernel_selector=kernel_selector,
            tensor_mapper=tensor_mapper,
            quantization_detector=quant_detector,
            config=config,
        )

        # Register with vLLM if available
        _register_with_vllm(
            weight_loader=weight_loader,
            xpu_detector=xpu_detector,
            kernel_selector=kernel_selector,
            tensor_mapper=tensor_mapper,
            arch_mapper=arch_mapper,
            quant_detector=quant_detector,
            model_registry=model_registry,
            model_discovery=model_discovery,
            config=config,
        )

        logger.info("vllm-xpu-gguf-plugin registered successfully")

    except ImportError as e:
        logger.warning("vLLM not available, plugin registration skipped: %s", e)
    except Exception as e:
        logger.error("Plugin registration failed: %s", e, exc_info=True)
        raise


def _register_with_vllm(
    weight_loader: "GGUFWeightLoader",
    xpu_detector: "XPUDetector",
    kernel_selector: "KernelSelector",
    tensor_mapper: "TensorMapper",
    arch_mapper: "ArchitectureMapper",
    quant_detector: "QuantizationDetector",
    model_registry: "ModelRegistry",
    model_discovery: "ModelDiscovery",
    config: "PluginConfig",
) -> None:
    """
    Register plugin components with vLLM's internal APIs.

    This uses vLLM's plugin registration mechanism to hook into
    model loading, weight initialization, and inference pipelines.
    """
    try:
        import vllm

        # Register GGUF weight loader
        if hasattr(vllm, "model_executor"):
            vllm.model_executor.parallel_state.register_gguf_loader(
                weight_loader,
            )
            logger.info("Registered GGUF weight loader with vLLM")

        # Register XPU device info
        if hasattr(vllm, "entrypoints"):
            from vllm.entrypoints import openai
            openai.register_xpu_backend(xpu_detector)
            logger.info("Registered XPU backend with vLLM")

        # Register model compatibility hooks
        if hasattr(vllm, "models"):
            from vllm.models import registry
            registry.register_gguf_architecture(
                arch_mapper=arch_mapper,
                tensor_mapper=tensor_mapper,
                quant_detector=quant_detector,
            )
            logger.info("Registered GGUF architecture hooks with vLLM")

    except (ImportError, AttributeError) as e:
        logger.debug("vLLM API not available for full registration: %s", e)
        # Plugin is still functional without vLLM integration
        # (can be used standalone for model discovery and compatibility checking)


def get_plugin_info() -> Dict[str, Any]:
    """
    Get plugin metadata for vLLM's plugin discovery system.

    Returns:
        Dictionary with plugin information.
    """
    return {
        "name": "vllm-xpu-gguf-plugin",
        "version": "0.1.0",
        "description": "GGUF model support for Intel XPU (Arc Pro B60/B70)",
        "author": "vllm-xpu-gguf-plugin contributors",
        "supported_formats": [
            "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
            "Q2_K", "Q3_K", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K",
            "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_NL", "IQ4_XS",
            "FP8_E4M3", "FP8_E5M2", "FP4_E2M1", "FP16", "BF16", "FP32",
        ],
        "supported_architectures": [
            "llama", "mistral", "mixtral", "gemma", "qwen", "phi",
            "falcon", "stablelm", "dolly", "pythia", "bloom",
            "deepseek", "yi", "zephyr", "tinyllama", "olmo",
            "internlm", "baichuan", "xverse", "command-r", "codellama",
        ],
        "supported_hardware": [
            "Intel Arc Pro B60",
            "Intel Arc Pro B70",
        ],
        "requires_xpu": True,
        "requires_gguf": True,
    }


def is_plugin_available() -> bool:
    """
    Check if the plugin can be loaded (all dependencies available).

    Returns:
        True if all dependencies are available.
    """
    try:
        # Check for PyTorch with XPU support
        import torch
        if not torch.xpu.is_available():
            logger.debug("PyTorch XPU not available")
            return False

        # Check for GGUF library
        try:
            import gguf
            return True
        except ImportError:
            logger.debug("gguf library not available")
            return False

    except ImportError:
        return False
