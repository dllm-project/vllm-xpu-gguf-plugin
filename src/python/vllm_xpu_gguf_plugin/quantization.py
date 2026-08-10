"""
Quantization format detection for GGUF models.

Detects quantization formats from GGUF tensor metadata and maps them
to optimal SYCL kernel configurations for Intel XPU hardware.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class QuantFormat(Enum):
    """GGUF quantization format identifiers."""
    # Block floating point
    Q4_0 = "Q4_0"
    Q4_1 = "Q4_1"
    Q5_0 = "Q5_0"
    Q5_1 = "Q5_1"
    Q8_0 = "Q8_0"
    Q8_1 = "Q8_1"

    # K-quant mixed precision
    Q2_K = "Q2_K"
    Q3_K = "Q3_K"
    Q4_K_M = "Q4_K_M"
    Q4_K_S = "Q4_K_S"
    Q5_K_M = "Q5_K_M"
    Q5_K_S = "Q5_K_S"
    Q6_K = "Q6_K"

    # Legacy / experimental
    IQ2_XXS = "IQ2_XXS"
    IQ2_XS = "IQ2_XS"
    IQ3_XXS = "IQ3_XXS"
    IQ4_NL = "IQ4_NL"
    IQ4_XS = "IQ4_XS"

    # Native floating point
    FP8_E4M3 = "FP8_E4M3"
    FP8_E5M2 = "FP8_E5M2"
    FP4_E2M1 = "FP4_E2M1"
    FP16 = "FP16"
    BF16 = "BF16"
    FP32 = "FP32"

    # Unknown
    UNKNOWN = "UNKNOWN"


class QuantGroup(Enum):
    """Quantization format group for kernel selection."""
    BLOCK_FLOAT = "block_float"
    K_QUANT = "k_quant"
    LEGACY = "legacy"
    NATIVE_FP = "native_fp"
    UNKNOWN = "unknown"


@dataclass
class QuantFormatInfo:
    """Detailed information about a quantization format."""
    format: QuantFormat
    group: QuantGroup
    bits_per_element: float
    block_size: int
    scale_type: str  # "single", "dual", "triple", "per_tensor"
    xmx_optimized: bool = False
    sycl_kernel: Optional[str] = None
    dequant_required: bool = True
    direct_matmul_supported: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["format"] = self.format.value
        d["group"] = self.group.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QuantFormatInfo":
        if "format" in d and isinstance(d["format"], str):
            d["format"] = QuantFormat(d["format"])
        if "group" in d and isinstance(d["group"], str):
            d["group"] = QuantGroup(d["group"])
        return cls(**d)


# Pre-defined format information
_QUANT_FORMATS: Dict[QuantFormat, QuantFormatInfo] = {
    # Block floating point formats
    QuantFormat.Q4_0: QuantFormatInfo(
        format=QuantFormat.Q4_0, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=4.0, block_size=32, scale_type="single",
        xmx_optimized=True, sycl_kernel="dequant_q4_0_xmx",
        dequant_required=True, notes="4-bit block floating point, 32-element blocks",
    ),
    QuantFormat.Q4_1: QuantFormatInfo(
        format=QuantFormat.Q4_1, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=4.125, block_size=32, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q4_1_xmx",
        dequant_required=True, notes="4.125-bit with min+scale per block",
    ),
    QuantFormat.Q5_0: QuantFormatInfo(
        format=QuantFormat.Q5_0, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=5.0, block_size=32, scale_type="single",
        xmx_optimized=True, sycl_kernel="dequant_q5_0_xmx",
        dequant_required=True, notes="5-bit block floating point",
    ),
    QuantFormat.Q5_1: QuantFormatInfo(
        format=QuantFormat.Q5_1, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=5.125, block_size=32, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q5_1_xmx",
        dequant_required=True, notes="5.125-bit with min+scale per block",
    ),
    QuantFormat.Q8_0: QuantFormatInfo(
        format=QuantFormat.Q8_0, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=8.0, block_size=32, scale_type="single",
        xmx_optimized=True, sycl_kernel="dequant_q8_0_xmx",
        dequant_required=True, notes="8-bit block floating point",
    ),
    QuantFormat.Q8_1: QuantFormatInfo(
        format=QuantFormat.Q8_1, group=QuantGroup.BLOCK_FLOAT,
        bits_per_element=8.125, block_size=256, scale_type="quad",
        xmx_optimized=True, sycl_kernel="dequant_q8_1_xmx",
        dequant_required=True, notes="8.125-bit with 4 scales per 256-element block",
    ),

    # K-quant mixed precision formats
    QuantFormat.Q2_K: QuantFormatInfo(
        format=QuantFormat.Q2_K, group=QuantGroup.K_QUANT,
        bits_per_element=2.06, block_size=256, scale_type="triple",
        xmx_optimized=True, sycl_kernel="dequant_q2_k_xmx",
        dequant_required=True, notes="~2-bit mixed precision (Q4+Q8+Q2 scales)",
    ),
    QuantFormat.Q3_K: QuantFormatInfo(
        format=QuantFormat.Q3_K, group=QuantGroup.K_QUANT,
        bits_per_element=3.25, block_size=256, scale_type="triple",
        xmx_optimized=True, sycl_kernel="dequant_q3_k_xmx",
        dequant_required=True, notes="~3.25-bit mixed precision",
    ),
    QuantFormat.Q4_K_M: QuantFormatInfo(
        format=QuantFormat.Q4_K_M, group=QuantGroup.K_QUANT,
        bits_per_element=3.56, block_size=256, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q4_k_m_xmx",
        dequant_required=True, notes="K-quant medium: Q4 + Q8 scales",
    ),
    QuantFormat.Q4_K_S: QuantFormatInfo(
        format=QuantFormat.Q4_K_S, group=QuantGroup.K_QUANT,
        bits_per_element=3.56, block_size=256, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q4_k_s_xmx",
        dequant_required=True, notes="K-quant small: Q4 + Q8 scales",
    ),
    QuantFormat.Q5_K_M: QuantFormatInfo(
        format=QuantFormat.Q5_K_M, group=QuantGroup.K_QUANT,
        bits_per_element=4.27, block_size=256, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q5_k_m_xmx",
        dequant_required=True, notes="K-quant medium: Q5 + Q8 scales",
    ),
    QuantFormat.Q5_K_S: QuantFormatInfo(
        format=QuantFormat.Q5_K_S, group=QuantGroup.K_QUANT,
        bits_per_element=4.27, block_size=256, scale_type="dual",
        xmx_optimized=True, sycl_kernel="dequant_q5_k_s_xmx",
        dequant_required=True, notes="K-quant small: Q5 + Q8 scales",
    ),
    QuantFormat.Q6_K: QuantFormatInfo(
        format=QuantFormat.Q6_K, group=QuantGroup.K_QUANT,
        bits_per_element=5.25, block_size=256, scale_type="triple",
        xmx_optimized=True, sycl_kernel="dequant_q6_k_xmx",
        dequant_required=True, notes="K-quant: Q4 + Q8 + Q2 scales",
    ),

    # Legacy / experimental
    QuantFormat.IQ2_XXS: QuantFormatInfo(
        format=QuantFormat.IQ2_XXS, group=QuantGroup.LEGACY,
        bits_per_element=1.56, block_size=256, scale_type="single",
        xmx_optimized=False, sycl_kernel="dequant_iq2_xxs_generic",
        dequant_required=True, notes="Extremely low-bit, high error rate",
    ),
    QuantFormat.IQ2_XS: QuantFormatInfo(
        format=QuantFormat.IQ2_XS, group=QuantGroup.LEGACY,
        bits_per_element=1.75, block_size=256, scale_type="single",
        xmx_optimized=False, sycl_kernel="dequant_iq2_xs_generic",
        dequant_required=True, notes="Very low-bit quantization",
    ),
    QuantFormat.IQ3_XXS: QuantFormatInfo(
        format=QuantFormat.IQ3_XXS, group=QuantGroup.LEGACY,
        bits_per_element=2.06, block_size=256, scale_type="single",
        xmx_optimized=False, sycl_kernel="dequant_iq3_xxs_generic",
        dequant_required=True, notes="Ultra-low-bit quantization",
    ),
    QuantFormat.IQ4_NL: QuantFormatInfo(
        format=QuantFormat.IQ4_NL, group=QuantGroup.LEGACY,
        bits_per_element=4.0, block_size=32, scale_type="per_tensor",
        xmx_optimized=True, sycl_kernel="dequant_iq4_nl_xmx",
        dequant_required=True, notes="Non-linear 4-bit quantization",
    ),
    QuantFormat.IQ4_XS: QuantFormatInfo(
        format=QuantFormat.IQ4_XS, group=QuantGroup.LEGACY,
        bits_per_element=3.44, block_size=256, scale_type="single",
        xmx_optimized=False, sycl_kernel="dequant_iq4_xs_generic",
        dequant_required=True, notes="Extended small 4-bit",
    ),

    # Native floating point
    QuantFormat.FP8_E4M3: QuantFormatInfo(
        format=QuantFormat.FP8_E4M3, group=QuantGroup.NATIVE_FP,
        bits_per_element=8.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=True, sycl_kernel="matmul_fp8_xmx",
        dequant_required=False, direct_matmul_supported=True,
        notes="Intel native FP8 E4M3 format",
    ),
    QuantFormat.FP8_E5M2: QuantFormatInfo(
        format=QuantFormat.FP8_E5M2, group=QuantGroup.NATIVE_FP,
        bits_per_element=8.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=True, sycl_kernel="matmul_fp8_xmx",
        dequant_required=False, direct_matmul_supported=True,
        notes="Intel native FP8 E5M2 format",
    ),
    QuantFormat.FP4_E2M1: QuantFormatInfo(
        format=QuantFormat.FP4_E2M1, group=QuantGroup.NATIVE_FP,
        bits_per_element=4.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=False, sycl_kernel="matmul_fp4_xmx",
        dequant_required=False, direct_matmul_supported=False,
        notes="Intel native FP4 format (planned)",
    ),
    QuantFormat.FP16: QuantFormatInfo(
        format=QuantFormat.FP16, group=QuantGroup.NATIVE_FP,
        bits_per_element=16.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=True, sycl_kernel="matmul_fp16_xmx",
        dequant_required=False, direct_matmul_supported=True,
        notes="Native FP16, direct XMX matmul",
    ),
    QuantFormat.BF16: QuantFormatInfo(
        format=QuantFormat.BF16, group=QuantGroup.NATIVE_FP,
        bits_per_element=16.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=True, sycl_kernel="matmul_bf16_xmx",
        dequant_required=False, direct_matmul_supported=True,
        notes="Native BF16, direct XMX matmul",
    ),
    QuantFormat.FP32: QuantFormatInfo(
        format=QuantFormat.FP32, group=QuantGroup.NATIVE_FP,
        bits_per_element=32.0, block_size=1, scale_type="per_tensor",
        xmx_optimized=False, sycl_kernel="matmul_fp32_generic",
        dequant_required=False, direct_matmul_supported=False,
        notes="Full precision FP32",
    ),
}


class QuantizationDetector:
    """
    Detects quantization formats from GGUF tensor metadata.

    Parses GGUF tensor type codes and maps them to QuantFormat enums,
    then determines optimal kernel configurations for XPU execution.
    """

    # GGUF tensor type codes to QuantFormat mapping
    GGUF_TENSOR_TYPE_MAP: Dict[int, QuantFormat] = {
        0: QuantFormat.FP32,
        1: QuantFormat.FP16,
        2: QuantFormat.Q4_0,
        3: QuantFormat.Q4_1,
        7: QuantFormat.Q5_0,
        8: QuantFormat.Q5_1,
        9: QuantFormat.Q8_0,
        10: QuantFormat.Q8_1,
        15: QuantFormat.Q2_K,
        16: QuantFormat.Q3_K,
        17: QuantFormat.Q4_K_M,
        18: QuantFormat.Q5_K_M,
        19: QuantFormat.Q6_K,
        20: QuantFormat.IQ2_XXS,
        21: QuantFormat.IQ2_XS,
        22: QuantFormat.IQ3_XXS,
        23: QuantFormat.IQ4_NL,
        24: QuantFormat.IQ4_XS,
        26: QuantFormat.FP8_E4M3,
        27: QuantFormat.FP8_E5M2,
        28: QuantFormat.BF16,
        29: QuantFormat.Q4_0,  # Q4_0 (alternate)
        30: QuantFormat.Q4_1,  # Q4_1 (alternate)
        31: QuantFormat.Q8_0,  # Q8_0 (alternate)
        32: QuantFormat.Q8_1,  # Q8_1 (alternate)
        33: QuantFormat.Q2_K,  # Q2_K (alternate)
        34: QuantFormat.Q3_K,  # Q3_K (alternate)
        35: QuantFormat.Q4_K_M,  # Q4_K_M (alternate)
        36: QuantFormat.Q5_K_M,  # Q5_K_M (alternate)
        37: QuantFormat.Q6_K,  # Q6_K (alternate)
    }

    # Reverse mapping: QuantFormat -> GGUF tensor type
    QUANT_TO_GGUF_TYPE: Dict[QuantFormat, int] = {v: k for k, v in GGUF_TENSOR_TYPE_MAP.items()}

    def __init__(self):
        self._format_info: Dict[QuantFormat, QuantFormatInfo] = dict(_QUANT_FORMATS)

    def detect_from_tensor_type(self, tensor_type: int) -> QuantFormat:
        """Detect quantization format from GGUF tensor type code."""
        return self.GGUF_TENSOR_TYPE_MAP.get(tensor_type, QuantFormat.UNKNOWN)

    def detect_from_tag(self, tag: str) -> QuantFormat:
        """Detect quantization format from a tag string."""
        tag_lower = tag.lower().replace("-", "_").replace(" ", "_")
        for qf in QuantFormat:
            if qf.value.lower().replace("_", "_") == tag_lower:
                return qf
        return QuantFormat.UNKNOWN

    def detect_from_tensor_data(self, tensor_data: bytes) -> QuantFormat:
        """
        Detect quantization format by reading GGUF tensor header.

        GGUF tensor header format:
          - name: string (length-prefixed)
          - n_dims: uint32
          - shape: array of uint64
          - type: uint32 (GGML type)

        This reads just the type field from raw tensor data.
        """
        import struct
        # Skip name (length-prefixed string)
        if len(tensor_data) < 4:
            return QuantFormat.UNKNOWN

        name_len = struct.unpack("<I", tensor_data[:4])[0]
        offset = 4 + name_len

        if offset + 4 > len(tensor_data):
            return QuantFormat.UNKNOWN

        # Read n_dims
        n_dims = struct.unpack("<I", tensor_data[offset:offset + 4])[0]
        offset += 4

        # Skip shape (n_dims * uint64)
        offset += n_dims * 8

        if offset + 4 > len(tensor_data):
            return QuantFormat.UNKNOWN

        # Read tensor type
        tensor_type = struct.unpack("<I", tensor_data[offset:offset + 4])[0]
        return self.detect_from_tensor_type(tensor_type)

    def get_format_info(self, quant_format: QuantFormat) -> Optional[QuantFormatInfo]:
        """Get detailed information about a quantization format."""
        return self._format_info.get(quant_format)

    def get_all_formats(self) -> Dict[QuantFormat, QuantFormatInfo]:
        """Get all registered quantization format information."""
        return dict(self._format_info)

    def get_xmx_optimized_formats(self) -> List[QuantFormat]:
        """Get all quantization formats with XMX optimization."""
        return [qf for qf, info in self._format_info.items() if info.xmx_optimized]

    def get_direct_matmul_formats(self) -> List[QuantFormat]:
        """Get formats that support direct (no dequant) matmul."""
        return [qf for qf, info in self._format_info.items() if info.direct_matmul_supported]

    def get_block_size(self, quant_format: QuantFormat) -> int:
        """Get the block size for a quantization format."""
        info = self._format_info.get(quant_format)
        return info.block_size if info else 0

    def get_bits_per_element(self, quant_format: QuantFormat) -> float:
        """Get bits per element for a quantization format."""
        info = self._format_info.get(quant_format)
        return info.bits_per_element if info else 0.0

    def estimate_model_size(self, num_parameters: int, quant_format: QuantFormat) -> float:
        """
        Estimate model size in GB for a given quantization format.

        Args:
            num_parameters: Total number of parameters.
            quant_format: Quantization format.

        Returns:
            Estimated size in GB.
        """
        info = self._format_info.get(quant_format)
        if not info:
            return 0.0
        bits_per_elem = info.bits_per_element
        total_bytes = num_parameters * bits_per_elem / 8.0
        return total_bytes / (1024 ** 3)

    def get_recommended_format(self, target_size_gb: float, quality_preference: str = "balanced") -> QuantFormat:
        """
        Recommend a quantization format based on target size and quality preference.

        Args:
            target_size_gb: Target model size in GB.
            quality_preference: "quality" (larger), "balanced" (medium), "size" (smaller).

        Returns:
            Recommended QuantFormat.
        """
        # Format tiers by quality
        quality_tiers = {
            "quality": [
                QuantFormat.Q8_0, QuantFormat.Q5_K_M, QuantFormat.Q5_K_S,
                QuantFormat.Q6_K, QuantFormat.Q4_K_M, QuantFormat.Q4_K_S,
            ],
            "balanced": [
                QuantFormat.Q5_K_M, QuantFormat.Q4_K_M, QuantFormat.Q5_K_S,
                QuantFormat.Q4_K_S, QuantFormat.Q8_0, QuantFormat.Q6_K,
            ],
            "size": [
                QuantFormat.Q4_K_M, QuantFormat.Q4_K_S, QuantFormat.Q5_K_M,
                QuantFormat.Q3_K, QuantFormat.Q2_K, QuantFormat.Q4_0,
            ],
        }

        tiers = quality_tiers.get(quality_preference, quality_tiers["balanced"])

        # Find the largest format that fits in target size
        for qf in tiers:
            info = self._format_info.get(qf)
            if info:
                # Assume ~7B parameter model as reference
                ref_params = 7_000_000_000
                estimated = self.estimate_model_size(ref_params, qf)
                if estimated <= target_size_gb:
                    return qf

        # Fallback to smallest available
        return QuantFormat.Q2_K

    def analyze_model_quantization(self, tensor_types: Dict[str, int]) -> Dict[str, Any]:
        """
        Analyze quantization distribution across all tensors in a model.

        Args:
            tensor_types: Mapping of tensor name -> GGUF tensor type code.

        Returns:
            Analysis dictionary with format distribution and recommendations.
        """
        format_counts: Dict[QuantFormat, int] = {}
        format_tensors: Dict[QuantFormat, List[str]] = {}

        for tensor_name, tensor_type in tensor_types.items():
            qf = self.detect_from_tensor_type(tensor_type)
            format_counts[qf] = format_counts.get(qf, 0) + 1
            format_tensors.setdefault(qf, []).append(tensor_name)

        # Determine dominant format (excluding UNKNOWN and FP32)
        non_trivial = {k: v for k, v in format_counts.items()
                       if k not in (QuantFormat.UNKNOWN, QuantFormat.FP32)}

        dominant = max(non_trivial, key=non_trivial.get) if non_trivial else QuantFormat.UNKNOWN

        return {
            "dominant_format": dominant,
            "format_distribution": {k.value: v for k, v in format_counts.items()},
            "total_tensors": sum(format_counts.values()),
            "unique_formats": len(non_trivial),
            "is_uniform": len(non_trivial) <= 1,
            "tensors_by_format": {k.value: v for k, v in format_tensors.items()},
        }
