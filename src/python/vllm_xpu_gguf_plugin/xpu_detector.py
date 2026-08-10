"""
Intel XPU hardware detection and capability querying.

Detects Intel Arc Pro GPU hardware, queries XMX matrix engine capabilities,
and determines optimal kernel configurations based on the specific GPU model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class XPUGeneration(Enum):
    """Intel Arc Pro GPU generations."""
    ALCHEMIST = "alchemist"       # Arc A-series (consumer)
    B60 = "b60"                    # Arc Pro B60 (Alchemist-X)
    B70 = "b70"                    # Arc Pro B70 (Battlemage)
    UNKNOWN = "unknown"


class XMXCapability(Enum):
    """XMX matrix engine capabilities."""
    INT8_256BIT = "int8_256bit"      # 32 elements @ 8-bit
    INT8_512BIT = "int8_512bit"      # 64 elements @ 8-bit
    BF16_256BIT = "bf16_256bit"      # 16 elements @ 16-bit
    BF16_512BIT = "bf16_512bit"      # 32 elements @ 16-bit
    FP16_256BIT = "fp16_256bit"      # 16 elements @ 16-bit
    FP16_512BIT = "fp16_512bit"      # 32 elements @ 16-bit
    INT4_256BIT = "int4_256bit"      # 32 elements @ 8-bit packed
    INT4_512BIT = "int4_512bit"      # 64 elements @ 8-bit packed
    ENHANCED_GEMM = "enhanced_gemm"  # Battlemage enhanced GEMM


@dataclass
class XMUCapabilities:
    """XMX matrix engine capabilities for a specific GPU."""
    generation: XPUGeneration
    xmx_int8_width: int = 0          # bits
    xmx_bf16_width: int = 0          # bits
    xmx_fp16_width: int = 0          # bits
    xmx_int4_width: int = 0          # bits
    xmx_cores: int = 0
    enhanced_gemm: bool = False
    max_work_group_size: int = 256
    max_num_sub_groups: int = 8
    supports_fp8: bool = True
    supports_fp4: bool = False
    supports_direct_int4_matmul: bool = False
    supports_direct_int8_matmul: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "XMUCapabilities":
        if "generation" in d and isinstance(d["generation"], str):
            d["generation"] = XPUGeneration(d["generation"])
        return cls(**d)


# Pre-defined XMX capabilities per GPU generation
_XMX_CAPABILITIES: Dict[XPUGeneration, XMUCapabilities] = {
    XPUGeneration.B60: XMUCapabilities(
        generation=XPUGeneration.B60,
        xmx_int8_width=256,
        xmx_bf16_width=256,
        xmx_fp16_width=256,
        xmx_int4_width=256,
        xmx_cores=128,
        max_work_group_size=256,
        max_num_sub_groups=8,
        supports_fp8=True,
        supports_fp4=False,
        supports_direct_int4_matmul=False,
        supports_direct_int8_matmul=True,
    ),
    XPUGeneration.B70: XMUCapabilities(
        generation=XPUGeneration.B70,
        xmx_int8_width=512,
        xmx_bf16_width=512,
        xmx_fp16_width=512,
        xmx_int4_width=512,
        xmx_cores=256,
        max_work_group_size=512,
        max_num_sub_groups=16,
        supports_fp8=True,
        supports_fp4=True,
        supports_direct_int4_matmul=True,
        supports_direct_int8_matmul=True,
        enhanced_gemm=True,
    ),
    XPUGeneration.ALCHEMIST: XMUCapabilities(
        generation=XPUGeneration.ALCHEMIST,
        xmx_int8_width=256,
        xmx_bf16_width=256,
        xmx_fp16_width=256,
        xmx_int4_width=256,
        xmx_cores=96,
        max_work_group_size=256,
        max_num_sub_groups=8,
        supports_fp8=False,
        supports_fp4=False,
        supports_direct_int4_matmul=False,
        supports_direct_int8_matmul=True,
    ),
    XPUGeneration.UNKNOWN: XMUCapabilities(
        generation=XPUGeneration.UNKNOWN,
        xmx_int8_width=0,
        xmx_bf16_width=0,
        xmx_fp16_width=0,
        xmx_int4_width=0,
        xmx_cores=0,
        max_work_group_size=256,
        max_num_sub_groups=8,
        supports_fp8=False,
        supports_fp4=False,
        supports_direct_int4_matmul=False,
        supports_direct_int8_matmul=False,
    ),
}


class XPUDetector:
    """
    Detects Intel XPU hardware and queries its capabilities.

    Uses PyTorch XPU backend or Level Zero APIs to detect GPU hardware
    and determine optimal kernel configurations.
    """

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._capabilities: Optional[XMUCapabilities] = None
        self._device_name: Optional[str] = None
        self._device_available: bool = False
        self._hbm_size_gb: float = 0.0
        self._driver_version: Optional[str] = None

    def detect(self) -> bool:
        """
        Detect Intel XPU hardware.

        Returns:
            True if XPU is detected and available.
        """
        try:
            import torch
            if not torch.xpu.is_available():
                logger.warning("PyTorch XPU backend not available")
                self._device_available = False
                return False

            self._device_available = True

            # Get device properties
            device_count = torch.xpu.device_count()
            if self.device_index >= device_count:
                logger.warning("Device index %d out of range (count=%d)", self.device_index, device_count)
                self._device_available = False
                return False

            device_name = torch.xpu.get_device_name(self.device_index)
            self._device_name = device_name

            # Query device properties
            props = torch.xpu.get_device_properties(self.device_index)
            self._hbm_size_gb = getattr(props, "total_memory", 0) / (1024 ** 3)

            # Detect generation
            self._capabilities = self._detect_generation(device_name)

            logger.info(
                "Detected XPU: %s (%d XMX cores, %.1f GB HBM)",
                device_name, self._capabilities.xmx_cores, self._hbm_size_gb,
            )
            return True

        except ImportError:
            logger.warning("PyTorch not available, falling back to Level Zero detection")
            return self._detect_via_level_zero()
        except Exception as e:
            logger.error("XPU detection failed: %s", e)
            self._device_available = False
            return False

    def _detect_via_level_zero(self) -> bool:
        """Fallback detection using Level Zero API."""
        try:
            import ctypes
            # Try to load Level Zero
            try:
                lz = ctypes.CDLL("libze_loader.so")
            except OSError:
                try:
                    lz = ctypes.CDLL("libze_loader.dylib")
                except OSError:
                    logger.warning("Level Zero library not found")
                    self._device_available = False
                    return False

            # Basic ZES detection
            self._device_available = True
            self._device_name = "Intel XPU (Level Zero detected)"
            self._capabilities = _XMX_CAPABILITIES[XPUGeneration.UNKNOWN]
            self._hbm_size_gb = 0.0

            logger.info("XPU detected via Level Zero (limited info)")
            return True

        except Exception as e:
            logger.error("Level Zero detection failed: %s", e)
            self._device_available = False
            return False

    def _detect_generation(self, device_name: str) -> XMUCapabilities:
        """Detect GPU generation from device name."""
        name_lower = device_name.lower()

        if "b70" in name_lower or "battlemage" in name_lower:
            return _XMX_CAPABILITIES[XPUGeneration.B70]
        elif "b60" in name_lower or "alchemist-x" in name_lower:
            return _XMX_CAPABILITIES[XPUGeneration.B60]
        elif "arc" in name_lower or "alchemist" in name_lower:
            return _XMX_CAPABILITIES[XPUGeneration.ALCHEMIST]

        return _XMX_CAPABILITIES[XPUGeneration.UNKNOWN]

    @property
    def is_available(self) -> bool:
        """Whether XPU is available."""
        return self._device_available

    @property
    def device_name(self) -> Optional[str]:
        """Detected device name."""
        return self._device_name

    @property
    def capabilities(self) -> Optional[XMUCapabilities]:
        """Detected XMX capabilities."""
        return self._capabilities

    @property
    def generation(self) -> XPUGeneration:
        """Detected GPU generation."""
        return self._capabilities.generation if self._capabilities else XPUGeneration.UNKNOWN

    @property
    def hbm_size_gb(self) -> float:
        """Total HBM memory in GB."""
        return self._hbm_size_gb

    def get_optimal_block_size(self, quant_format: str) -> int:
        """
        Get optimal work group block size for a quantization format.

        Args:
            quant_format: Quantization format string (e.g. "Q4_K_M").

        Returns:
            Optimal block size for the detected hardware.
        """
        if not self._capabilities:
            return 256

        caps = self._capabilities
        bits_width = max(caps.xmx_int8_width, caps.xmx_bf16_width)

        # Block sizes that align well with XMX widths
        if bits_width >= 512:
            return 512
        elif bits_width >= 256:
            return 256
        return 128

    def get_kernel_config(self, quant_format: str, architecture: str) -> Dict[str, Any]:
        """
        Get optimal kernel configuration for a quantization format and architecture.

        Args:
            quant_format: Quantization format string.
            architecture: Model architecture name.

        Returns:
            Kernel configuration dictionary.
        """
        if not self._capabilities:
            return {"kernel": "generic_dequant", "block_size": 256, "xmx_optimized": False}

        caps = self._capabilities
        block_size = self.get_optimal_block_size(quant_format)

        # Determine kernel type based on format and capabilities
        if quant_format in ("FP8_E4M3", "FP8_E5M2"):
            kernel = "matmul_fp8_xmx" if caps.supports_fp8 else "dequant_fp8_generic"
            xmx_opt = caps.supports_fp8
        elif quant_format in ("FP16", "BF16"):
            kernel = f"matmul_{quant_format.lower()}_xmx"
            xmx_opt = True
        elif quant_format.startswith("Q4_K") or quant_format.startswith("Q5_K"):
            kernel = f"dequant_{quant_format.lower()}_xmx"
            xmx_opt = True
        elif quant_format.startswith("Q8"):
            kernel = f"dequant_{quant_format.lower()}_xmx"
            xmx_opt = True
        elif caps.supports_direct_int4_matmul and quant_format.startswith("Q2"):
            kernel = f"direct_int4_matmul_xmx"
            xmx_opt = True
        else:
            kernel = "generic_dequant"
            xmx_opt = False

        return {
            "kernel": kernel,
            "block_size": block_size,
            "xmx_optimized": xmx_opt,
            "work_group_size": min(block_size, caps.max_work_group_size),
            "num_sub_groups": min(caps.max_num_sub_groups, 8),
            "architecture": architecture,
        }

    def get_memory_estimate(self, num_parameters: int, quant_format: str) -> Dict[str, float]:
        """
        Estimate memory requirements for a model.

        Args:
            num_parameters: Total parameter count.
            quant_format: Quantization format.

        Returns:
            Dictionary with memory estimates (weights, kv_cache, total).
        """
        # Bits per element for common formats
        bpe_map = {
            "Q2_K": 2.06, "Q3_K": 3.25, "Q4_0": 4.0, "Q4_1": 4.125,
            "Q4_K_M": 3.56, "Q4_K_S": 3.56, "Q4_K": 3.56,
            "Q5_0": 5.0, "Q5_1": 5.125, "Q5_K_M": 4.27, "Q5_K_S": 4.27, "Q5_K": 4.27,
            "Q6_K": 5.25, "Q8_0": 8.0, "Q8_1": 8.125,
            "FP8_E4M3": 8.0, "FP8_E5M2": 8.0,
            "FP16": 16.0, "BF16": 16.0, "FP32": 32.0,
        }

        bpe = bpe_map.get(quant_format, 4.0)  # Default to ~Q4_K_M

        # Weight memory
        weight_bytes = num_parameters * bpe / 8.0
        weight_gb = weight_bytes / (1024 ** 3)

        # KV cache estimate (per token, per layer)
        # Assume 7B model, 32 layers, 4096 hidden, 8 K/V heads
        kv_per_token_bytes = 32 * 2 * 4096 * 2 * 2  # 2 for K+V, 2 for FP16
        kv_cache_gb = kv_per_token_bytes / (1024 ** 3)

        # Total with 20% overhead
        total_gb = weight_gb * 1.2 + kv_cache_gb

        return {
            "weights_gb": round(weight_gb, 2),
            "kv_cache_gb": round(kv_cache_gb, 4),
            "overhead_gb": round(weight_gb * 0.2, 2),
            "total_estimated_gb": round(total_gb, 2),
            "bits_per_element": bpe,
            "fits_in_device": total_gb <= self._hbm_size_gb * 0.9 if self._hbm_size_gb > 0 else False,
        }

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the detected XPU hardware."""
        return {
            "available": self._device_available,
            "device_name": self._device_name,
            "generation": self.generation.value,
            "xmx_cores": self._capabilities.xmx_cores if self._capabilities else 0,
            "hbm_gb": round(self._hbm_size_gb, 1),
            "xmx_int8_width": self._capabilities.xmx_int8_width if self._capabilities else 0,
            "xmx_bf16_width": self._capabilities.xmx_bf16_width if self._capabilities else 0,
            "supports_fp8": self._capabilities.supports_fp8 if self._capabilities else False,
            "supports_fp4": self._capabilities.supports_fp4 if self._capabilities else False,
            "enhanced_gemm": self._capabilities.enhanced_gemm if self._capabilities else False,
        }
