"""
Architecture detection and mapping for GGUF models.

Maps GGUF model architectures to vLLM-compatible tensor layouts,
attention mechanisms, and kernel configurations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class AttentionType(Enum):
    """Type of attention mechanism."""
    FULL = "full"
    GQA = "gqa"  # Grouped Query Attention
    MQA = "mqa"  # Multi-Query Attention
    MOE = "moe"  # Mixture of Experts
    SSM = "ssm"  # State Space Model (Mamba)
    RNN = "rnn"  # Recurrent (RWKV)


class PositionEmbedding(Enum):
    """Position embedding type."""
    ROPE = "rope"
    ALIBI = "alibi"
    RELATIVE = "relative"
    NONE = "none"


class ActivationFunction(Enum):
    """Activation function used in the architecture."""
    SILU = "silu"
    GELU = "gelu"
    RELU = "relu"
    SWIGLU = "swiglu"
    GEGLU = "geglu"
    HELSIGMOID = "helsigmoid"


@dataclass
class ArchitectureConfig:
    """Configuration for a model architecture family."""
    name: str
    display_name: str
    attention_type: AttentionType = AttentionType.FULL
    position_embedding: PositionEmbedding = PositionEmbedding.ROPE
    activation: ActivationFunction = ActivationFunction.SILU
    hidden_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    intermediate_size: Optional[int] = None
    vocab_size: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    tie_word_embeddings: bool = False
    use_bias: bool = False
    rms_norm_eps: float = 1e-5
    sliding_window: Optional[int] = None
    num_experts: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    ssm_ratio: Optional[float] = None
    is_moe: bool = False
    is_ssm: bool = False
    is_rnncell: bool = False
    supported_quantizations: List[str] = field(default_factory=lambda: [
        "Q4_K_M", "Q5_K_M", "Q8_0", "Q4_K_S", "Q5_K_S", "Q6_K", "Q2_K", "Q3_K",
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_1",
        "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_NL", "IQ4_XS",
        "FP8_E4M3", "FP8_E5M2", "FP4_E2M1",
    ])
    xmx_optimized: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attention_type"] = self.attention_type.value
        d["position_embedding"] = self.position_embedding.value
        d["activation"] = self.activation.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchitectureConfig":
        if "attention_type" in d and isinstance(d["attention_type"], str):
            d["attention_type"] = AttentionType(d["attention_type"])
        if "position_embedding" in d and isinstance(d["position_embedding"], str):
            d["position_embedding"] = PositionEmbedding(d["position_embedding"])
        if "activation" in d and isinstance(d["activation"], str):
            d["activation"] = ActivationFunction(d["activation"])
        return cls(**d)


class ArchitectureMapper:
    """
    Maps model architecture names to configuration objects.

    Handles both known architectures with predefined configs and
    dynamic detection from model config files.
    """

    def __init__(self):
        self._configs: Dict[str, ArchitectureConfig] = {}
        self._aliases: Dict[str, str] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        """Register all built-in architecture configurations."""

        # LLaMA family
        self._register(ArchitectureConfig(
            name="llama",
            display_name="LLaMA / LLaMA-2 / LLaMA-3",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Primary target architecture. Full XMX optimization.",
        ))
        self._register_alias("llama", ["llama", "llamaforcausallm", "llamamodel", "llamaforsequenceclassification"])

        # Mistral family
        self._register(ArchitectureConfig(
            name="mistral",
            display_name="Mistral",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            sliding_window=4096,
            notes="Supports sliding window attention.",
        ))
        self._register_alias("mistral", ["mistralforcausallm", "mistralmodel"])

        # Mixtral (MoE)
        self._register(ArchitectureConfig(
            name="mixtral",
            display_name="Mixtral",
            attention_type=AttentionType.MOE,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            sliding_window=4096,
            is_moe=True,
            notes="Mixture of Experts with sliding window attention.",
        ))
        self._register_alias("mixtral", ["mixtralforcausallm", "mixtralmoe"])

        # Gemma family
        self._register(ArchitectureConfig(
            name="gemma",
            display_name="Gemma / Gemma 2",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SWIGLU,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=True,
            notes="Google's Gemma family with SwiGLU activation.",
        ))
        self._register_alias("gemma", ["gemmaforcausallm", "gemmamodel", "gemma2forcausallm"])

        # Qwen family
        self._register(ArchitectureConfig(
            name="qwen",
            display_name="Qwen / Qwen2 / Qwen2.5",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SWIGLU,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            notes="Alibaba's Qwen family with large RoPE theta.",
        ))
        self._register_alias("qwen", ["qwenforcausallm", "qwen2forcausallm", "qwen2_5forcausallm", "qwenmodel"])

        # Phi family
        self._register(ArchitectureConfig(
            name="phi",
            display_name="Phi / Phi-2 / Phi-3",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.GELU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Microsoft's Phi family.",
        ))
        self._register_alias("phi", ["phiforcausallm", "phimoe", "phi3forcausallm"])

        # Falcon
        self._register(ArchitectureConfig(
            name="falcon",
            display_name="Falcon",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ALIBI,
            activation=ActivationFunction.RELU,
            rms_norm_eps=1e-5,
            use_bias=True,
            notes="TII's Falcon with ALiBi position embeddings.",
        ))
        self._register_alias("falcon", ["falconforcausallm", "falconmodel", "bloomforcausallm"])

        # StableLM
        self._register(ArchitectureConfig(
            name="stablelm",
            display_name="StableLM",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SWIGLU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Stability AI's StableLM family.",
        ))
        self._register_alias("stablelm", ["stablelmforcausallm", "stablelmmodel"])

        # Dolly
        self._register(ArchitectureConfig(
            name="dolly",
            display_name="Dolly",
            attention_type=AttentionType.FULL,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.GELU,
            rms_norm_eps=1e-5,
            use_bias=True,
            notes="Databricks' Dolly model.",
        ))
        self._register_alias("dolly", ["dollyv2forcausallm"])

        # Pythia
        self._register(ArchitectureConfig(
            name="pythia",
            display_name="Pythia",
            attention_type=AttentionType.FULL,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.GELU,
            rms_norm_eps=1e-5,
            use_bias=True,
            notes="EleutherAI's Pythia family.",
        ))
        self._register_alias("pythia", ["gptneoxforcausallm", "gptneoxmodel"])

        # BLOOM
        self._register(ArchitectureConfig(
            name="bloom",
            display_name="BLOOM",
            attention_type=AttentionType.FULL,
            position_embedding=PositionEmbedding.NONE,
            activation=ActivationFunction.GELU,
            rms_norm_eps=1e-5,
            use_bias=True,
            notes="BigScience's BLOOM model.",
        ))
        self._register_alias("bloom", ["bloomforcausallm", "bloommodel"])

        # GPT-NeoX
        self._register(ArchitectureConfig(
            name="gpt-neox",
            display_name="GPT-NeoX",
            attention_type=AttentionType.FULL,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.GELU,
            rms_norm_eps=1e-5,
            use_bias=True,
            notes="GPT-NeoX architecture family.",
        ))
        self._register_alias("gpt-neox", ["gptneoxforcausallm", "gptneoxmodel"])

        # DeepSeek
        self._register(ArchitectureConfig(
            name="deepseek",
            display_name="DeepSeek",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SWIGLU,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            notes="DeepSeek models including MoE variants.",
        ))
        self._register_alias("deepseek", ["deepseekforcausallm", "deepseekmoe", "deepseekcoderforcausallm"])

        # Yi
        self._register(ArchitectureConfig(
            name="yi",
            display_name="Yi",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=5000000.0,
            notes="01.AI's Yi models with large RoPE theta.",
        ))
        self._register_alias("yi", ["yiforcausallm", "yimodel"])

        # Zephyr
        self._register(ArchitectureConfig(
            name="zephyr",
            display_name="Zephyr",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="HuggingFace's Zephyr (LLaMA derivative).",
        ))
        self._register_alias("zephyr", ["zephyrforcausallm"])

        # TinyLlama
        self._register(ArchitectureConfig(
            name="tinyllama",
            display_name="TinyLlama",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Small LLaMA variant optimized for efficiency.",
        ))
        self._register_alias("tinyllama", ["tinyllamaforcausallm", "tinyllamamodel"])

        # OLMo
        self._register(ArchitectureConfig(
            name="olmo",
            display_name="OLMo",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            use_bias=False,
            notes="Allen AI's OLMo model.",
        ))
        self._register_alias("olmo", ["olmoforcausallm", "olmomodel"])

        # InternLM
        self._register(ArchitectureConfig(
            name="internlm",
            display_name="InternLM",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SWIGLU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="InternLM from Shanghai AI Lab.",
        ))
        self._register_alias("internlm", ["internlmforcausallm", "internlm2forcausallm"])

        # Baichuan
        self._register(ArchitectureConfig(
            name="baichuan",
            display_name="Baichuan",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Baichuan models.",
        ))
        self._register_alias("baichuan", ["baichuanforcausallm", "baichuan2forcausallm"])

        # XVERSE
        self._register(ArchitectureConfig(
            name="xverse",
            display_name="XVERSE",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=1000000.0,
            notes="XVERSE models.",
        ))
        self._register_alias("xverse", ["xverseforcausallm"])

        # Command-R
        self._register(ArchitectureConfig(
            name="command-r",
            display_name="Command-R",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=5000000.0,
            notes="Cohere's Command-R family.",
        ))
        self._register_alias("command-r", ["commandrforcausallm"])

        # Mamba (SSM)
        self._register(ArchitectureConfig(
            name="mamba",
            display_name="Mamba / Mamba-2",
            attention_type=AttentionType.SSM,
            position_embedding=PositionEmbedding.NONE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            is_ssm=True,
            notes="State Space Model architecture. Partial support.",
        ))
        self._register_alias("mamba", ["mambaforcausallm", "mambamodel", "mambahybridforcausallm"])

        # RWKV
        self._register(ArchitectureConfig(
            name="rwkv",
            display_name="RWKV",
            attention_type=AttentionType.RNN,
            position_embedding=PositionEmbedding.NONE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            is_rnncell=True,
            notes="RNN architecture. Limited support.",
        ))
        self._register_alias("rwkv", ["rwkvforcausallm", "rwkvrnncell"])

        # CodeLlama
        self._register(ArchitectureConfig(
            name="codellama",
            display_name="CodeLlama",
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            notes="Meta's CodeLlama (LLaMA derivative for code).",
        ))
        self._register_alias("codellama", ["codellamaforcausallm"])

    def _register(self, config: ArchitectureConfig) -> None:
        """Register an architecture configuration."""
        self._configs[config.name] = config

    def _register_alias(self, name: str, aliases: List[str]) -> None:
        """Register aliases for an architecture."""
        for alias in aliases:
            self._aliases[alias.lower()] = name

    def get_config(self, architecture: str) -> Optional[ArchitectureConfig]:
        """Get architecture config by name or alias."""
        architecture_lower = architecture.lower().strip()

        # Direct lookup
        if architecture_lower in self._configs:
            return self._configs[architecture_lower]

        # Alias lookup
        if architecture_lower in self._aliases:
            canonical = self._aliases[architecture_lower]
            return self._configs.get(canonical)

        # Try to match partial names
        for alias, canonical in self._aliases.items():
            if alias in architecture_lower or architecture_lower in alias:
                return self._configs.get(canonical)

        return None

    def detect_architecture(self, config_data: Dict[str, Any]) -> Optional[ArchitectureConfig]:
        """
        Detect architecture from a model's config.json data.

        Args:
            config_data: The model's config.json content.

        Returns:
            ArchitectureConfig if detected, None otherwise.
        """
        # Try architectures field first
        architectures = config_data.get("architectures", [])
        if architectures:
            arch_name = architectures[0]
            return self.get_config(arch_name)

        # Try model_type field
        model_type = config_data.get("model_type", "")
        if model_type:
            return self.get_config(model_type)

        # Try _name_or_path
        name_or_path = config_data.get("_name_or_path", "")
        if name_or_path:
            return self.get_config(name_or_path)

        return None

    def get_all_architectures(self) -> List[ArchitectureConfig]:
        """Get all registered architecture configurations."""
        return list(self._configs.values())

    def get_supported_architectures(self) -> List[str]:
        """Get list of all supported architecture names."""
        return list(self._configs.keys())

    def is_supported(self, architecture: str) -> bool:
        """Check if an architecture is supported."""
        return self.get_config(architecture) is not None

    def register_dynamic(self, config: ArchitectureConfig) -> None:
        """Register a dynamically discovered architecture."""
        self._configs[config.name] = config
        logger.info("Registered dynamic architecture: %s (%s)", config.display_name, config.name)
