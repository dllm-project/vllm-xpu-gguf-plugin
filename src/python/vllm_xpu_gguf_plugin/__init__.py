"""
vllm-xpu-gguf-plugin: Run GGUF quantized models on Intel XPU (Arc Pro B60/B70).

Provides vLLM plugin hooks for loading GGUF weights, SYCL dequantization kernels,
and XMX-optimized inference on Intel Arc Pro GPUs.
"""

__version__ = "0.1.0"
__all__ = [
    "register_plugin",
    "GGUFWeightLoader",
    "ModelDiscovery",
    "ArchitectureMapper",
    "ModelRegistry",
    "QuantizationDetector",
    "XPUDetector",
    "KernelSelector",
    "TensorMapper",
]

from .plugin import register_plugin
from .weight_loader import GGUFWeightLoader
from .model_discovery import ModelDiscovery
from .architecture import ArchitectureMapper
from .registry import ModelRegistry
from .quantization import QuantizationDetector
from .xpu_detector import XPUDetector
from .kernel_selector import KernelSelector
from .tensor_mapper import TensorMapper
