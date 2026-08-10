"""
SYCL kernel selector for vllm-xpu-gguf-plugin.

Selects optimal SYCL/DPC++ kernels based on quantization format,
XPU hardware capabilities, and model architecture.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class KernelType(Enum):
    """Types of SYCL kernels."""
    DEQUANTIZE = "dequantize"
    MATMUL = "matmul"
    BLOCK_SCALE = "block_scale_apply"
    ROPE = "rope_apply"
    NORM = "norm_apply"
    MOE_ROUTING = "moe_routing"
    KV_CACHE = "kv_cache_manage"


class KernelOptimization(Enum):
    """Kernel optimization level."""
    GENERIC = "generic"
    XMX_BASIC = "xmx_basic"
    XMX_OPTIMIZED = "xmx_optimized"
    XMX_ADVANCED = "xmx_advanced"


@dataclass
class KernelSpec:
    """Specification for a SYCL kernel."""
    name: str
    kernel_type: KernelType
    optimization: KernelOptimization
    quant_formats: List[str] = field(default_factory=list)
    architectures: List[str] = field(default_factory=list)
    min_xmx_width: int = 256
    block_sizes: List[int] = field(default_factory=lambda: [256])
    work_group_size: int = 256
    num_sub_groups: int = 8
    requires_fp8: bool = False
    requires_fp4: bool = False
    requires_enhanced_gemm: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KernelSpec":
        if "kernel_type" in d and isinstance(d["kernel_type"], str):
            d["kernel_type"] = KernelType(d["kernel_type"])
        if "optimization" in d and isinstance(d["optimization"], str):
            d["optimization"] = KernelOptimization(d["optimization"])
        return cls(**d)


class KernelSelector:
    """
    Selects optimal SYCL kernels for GGUF inference on Intel XPU.

    Matches quantization formats and hardware capabilities to
    the best available kernel implementation.
    """

    def __init__(self):
        self._kernels: Dict[str, KernelSpec] = {}
        self._register_kernels()

    def _register_kernels(self) -> None:
        """Register all available SYCL kernels."""

        # --- Dequantization kernels ---

        self._register(KernelSpec(
            name="dequant_q4_0_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q4_0"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-optimized Q4_0 dequantization kernel",
        ))

        self._register(KernelSpec(
            name="dequant_q4_1_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q4_1"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-optimized Q4_1 dequantization kernel (dual-scale)",
        ))

        self._register(KernelSpec(
            name="dequant_q5_0_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q5_0"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-optimized Q5_0 dequantization kernel",
        ))

        self._register(KernelSpec(
            name="dequant_q5_1_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q5_1"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-optimized Q5_1 dequantization kernel (dual-scale)",
        ))

        self._register(KernelSpec(
            name="dequant_q8_0_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q8_0"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-optimized Q8_0 dequantization kernel",
        ))

        self._register(KernelSpec(
            name="dequant_q8_1_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q8_1"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=256,
            description="XMX-optimized Q8_1 dequantization kernel (quad-scale)",
        ))

        # K-quant dequantization kernels
        self._register(KernelSpec(
            name="dequant_q2_k_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q2_K"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q2_K dequantization (triple-scale)",
        ))

        self._register(KernelSpec(
            name="dequant_q3_k_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q3_K"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q3_K dequantization (triple-scale)",
        ))

        self._register(KernelSpec(
            name="dequant_q4_k_m_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q4_K_M"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q4_K_M dequantization (dual-scale: Q4+Q8)",
        ))

        self._register(KernelSpec(
            name="dequant_q4_k_s_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q4_K_S"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q4_K_S dequantization (dual-scale: Q4+Q8)",
        ))

        self._register(KernelSpec(
            name="dequant_q5_k_m_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q5_K_M"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q5_K_M dequantization (dual-scale: Q5+Q8)",
        ))

        self._register(KernelSpec(
            name="dequant_q5_k_s_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q5_K_S"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q5_K_S dequantization (dual-scale: Q5+Q8)",
        ))

        self._register(KernelSpec(
            name="dequant_q6_k_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["Q6_K"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="XMX-optimized Q6_K dequantization (triple-scale)",
        ))

        # IQ format dequantization kernels
        self._register(KernelSpec(
            name="dequant_iq2_xxs_generic",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.GENERIC,
            quant_formats=["IQ2_XXS"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=0,
            block_sizes=[256],
            work_group_size=256,
            description="Generic IQ2_XXS dequantization (no XMX optimization)",
        ))

        self._register(KernelSpec(
            name="dequant_iq2_xs_generic",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.GENERIC,
            quant_formats=["IQ2_XS"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=0,
            block_sizes=[256],
            work_group_size=256,
            description="Generic IQ2_XS dequantization (no XMX optimization)",
        ))

        self._register(KernelSpec(
            name="dequant_iq3_xxs_generic",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.GENERIC,
            quant_formats=["IQ3_XXS"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=0,
            block_sizes=[256],
            work_group_size=256,
            description="Generic IQ3_XXS dequantization (no XMX optimization)",
        ))

        self._register(KernelSpec(
            name="dequant_iq4_nl_xmx",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.XMX_BASIC,
            quant_formats=["IQ4_NL"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[32],
            work_group_size=256,
            description="XMX-basic IQ4_NL dequantization (non-linear 4-bit)",
        ))

        # --- Direct matmul kernels ---

        self._register(KernelSpec(
            name="matmul_fp8_xmx",
            kernel_type=KernelType.MATMUL,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["FP8_E4M3", "FP8_E5M2"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            requires_fp8=True,
            block_sizes=[256],
            work_group_size=512,
            description="Direct FP8 matmul via XMX (no dequantization needed)",
        ))

        self._register(KernelSpec(
            name="matmul_fp16_xmx",
            kernel_type=KernelType.MATMUL,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["FP16"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="Direct FP16 matmul via XMX",
        ))

        self._register(KernelSpec(
            name="matmul_bf16_xmx",
            kernel_type=KernelType.MATMUL,
            optimization=KernelOptimization.XMX_OPTIMIZED,
            quant_formats=["BF16"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=256,
            block_sizes=[256],
            work_group_size=512,
            description="Direct BF16 matmul via XMX",
        ))

        self._register(KernelSpec(
            name="direct_int4_matmul_xmx",
            kernel_type=KernelType.MATMUL,
            optimization=KernelOptimization.XMX_ADVANCED,
            quant_formats=["Q2_K"],
            architectures=["llama", "mistral", "gemma", "qwen", "phi", "falcon",
                          "stablelm", "dolly", "pythia", "bloom", "deepseek", "yi",
                          "zephyr", "tinyllama", "olmo", "internlm", "baichuan",
                          "xverse", "command-r", "codellama"],
            min_xmx_width=512,
            requires_enhanced_gemm=True,
            block_sizes=[256],
            work_group_size=512,
            description="Direct INT4 matmul via XMX (Battlemage only)",
        ))

        # --- Generic fallback kernels ---

        self._register(KernelSpec(
            name="generic_dequant",
            kernel_type=KernelType.DEQUANTIZE,
            optimization=KernelOptimization.GENERIC,
            quant_formats=[],  # Matches all
            architectures=[],  # Matches all
            min_xmx_width=0,
            block_sizes=[256],
            work_group_size=256,
            description="Generic dequantization fallback kernel",
        ))

        self._register(KernelSpec(
            name="generic_matmul",
            kernel_type=KernelType.MATMUL,
            optimization=KernelOptimization.GENERIC,
            quant_formats=[],
            architectures=[],
            min_xmx_width=0,
            block_sizes=[256],
            work_group_size=256,
            description="Generic matmul fallback kernel",
        ))

    def _register(self, kernel: KernelSpec) -> None:
        """Register a kernel specification."""
        self._kernels[kernel.name] = kernel

    def select_kernel(
        self,
        quant_format: str,
        architecture: str,
        xmx_int8_width: int = 256,
        supports_fp8: bool = False,
        supports_fp4: bool = False,
        enhanced_gemm: bool = False,
    ) -> KernelSpec:
        """
        Select the optimal kernel for given parameters.

        Selection priority:
        1. Exact match with hardware requirements satisfied
        2. XMX-optimized match
        3. XMX-basic match
        4. Generic fallback

        Args:
            quant_format: Quantization format string.
            architecture: Model architecture name.
            xmx_int8_width: XMX INT8 width in bits.
            supports_fp8: Whether hardware supports FP8.
            supports_fp4: Whether hardware supports FP4.
            enhanced_gemm: Whether hardware has enhanced GEMM.

        Returns:
            Best matching KernelSpec.
        """
        candidates = []

        for kernel in self._kernels.values():
            # Check quantization format match
            if kernel.quant_formats and quant_format not in kernel.quant_formats:
                continue

            # Check architecture match
            if kernel.architectures and architecture not in kernel.architectures:
                continue

            # Check hardware requirements
            if kernel.min_xmx_width > xmx_int8_width:
                continue
            if kernel.requires_fp8 and not supports_fp8:
                continue
            if kernel.requires_fp4 and not supports_fp4:
                continue
            if kernel.requires_enhanced_gemm and not enhanced_gemm:
                continue

            candidates.append(kernel)

        if not candidates:
            # Return generic fallback
            return self._kernels["generic_dequant"]

        # Sort by optimization level (prefer higher optimization)
        optimization_order = {
            KernelOptimization.XMX_ADVANCED: 4,
            KernelOptimization.XMX_OPTIMIZED: 3,
            KernelOptimization.XMX_BASIC: 2,
            KernelOptimization.GENERIC: 1,
        }

        candidates.sort(
            key=lambda k: (optimization_order.get(k.optimization, 0), -len(k.quant_formats)),
            reverse=True,
        )

        return candidates[0]

    def get_kernel_for_format(self, quant_format: str) -> List[KernelSpec]:
        """Get all kernels that support a given quantization format."""
        return [k for k in self._kernels.values()
                if not k.quant_formats or quant_format in k.quant_formats]

    def get_all_kernels(self) -> List[KernelSpec]:
        """Get all registered kernel specifications."""
        return list(self._kernels.values())

    def get_kernel_names(self) -> List[str]:
        """Get all registered kernel names."""
        return list(self._kernels.keys())

    def get_xmx_optimized_kernels(self) -> List[KernelSpec]:
        """Get all XMX-optimized kernels."""
        return [k for k in self._kernels.values()
                if k.optimization in (KernelOptimization.XMX_OPTIMIZED, KernelOptimization.XMX_ADVANCED)]

    def register_custom_kernel(self, kernel: KernelSpec) -> None:
        """Register a custom kernel specification."""
        self._kernels[kernel.name] = kernel
        logger.info("Registered custom kernel: %s (%s)", kernel.name, kernel.optimization.value)
