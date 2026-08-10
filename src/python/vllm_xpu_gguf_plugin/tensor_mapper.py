"""
GGUF tensor name to vLLM tensor name mapping.

Maps GGUF-format tensor names to vLLM's expected tensor name conventions
for each supported model architecture.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TensorMapping:
    """Mapping from GGUF tensor name pattern to vLLM tensor name."""
    gguf_pattern: str
    vllm_name: str
    tensor_type: str  # "weight", "bias", "norm", "embedding", "output"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TensorMapping":
        return cls(**d)


class TensorMapper:
    """
    Maps GGUF tensor names to vLLM tensor names per architecture.

    Handles the naming convention differences between GGUF (llama.cpp)
    and vLLM's internal tensor naming.
    """

    def __init__(self):
        self._arch_mappings: Dict[str, Dict[str, TensorMapping]] = {}
        self._register_architecture_mappings()

    def _register_architecture_mappings(self) -> None:
        """Register tensor name mappings for all supported architectures."""
        self._register_llama_mapping()
        self._register_mistral_mapping()
        self._register_mixtral_mapping()
        self._register_gemma_mapping()
        self._register_qwen_mapping()
        self._register_phi_mapping()
        self._register_falcon_mapping()
        self._register_stablelm_mapping()
        self._register_dolly_mapping()
        self._register_pythia_mapping()
        self._register_bloom_mapping()
        self._register_deepseek_mapping()
        self._register_yi_mapping()
        self._register_zephyr_mapping()
        self._register_tinyllama_mapping()
        self._register_olmo_mapping()
        self._register_internlm_mapping()
        self._register_baichuan_mapping()
        self._register_xverse_mapping()
        self._register_command_r_mapping()
        self._register_codellama_mapping()

    def _register_llama_mapping(self) -> None:
        """Register LLaMA tensor name mappings."""
        mappings = {
            "model.embed_tokens.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="model.embed_tokens.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "model.layers.{}.self_attn.q_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_q.weight",
                vllm_name="model.layers.{i}.self_attn.q_proj.weight",
                tensor_type="weight",
                description="Self-attention Q projection",
            ),
            "model.layers.{}.self_attn.k_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_k.weight",
                vllm_name="model.layers.{i}.self_attn.k_proj.weight",
                tensor_type="weight",
                description="Self-attention K projection",
            ),
            "model.layers.{}.self_attn.v_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_v.weight",
                vllm_name="model.layers.{i}.self_attn.v_proj.weight",
                tensor_type="weight",
                description="Self-attention V projection",
            ),
            "model.layers.{}.self_attn.o_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="model.layers.{i}.self_attn.o_proj.weight",
                tensor_type="weight",
                description="Self-attention output projection",
            ),
            "model.layers.{}.mlp.gate_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_gate.weight",
                vllm_name="model.layers.{i}.mlp.gate_proj.weight",
                tensor_type="weight",
                description="MLP gate projection",
            ),
            "model.layers.{}.mlp.up_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="model.layers.{i}.mlp.up_proj.weight",
                tensor_type="weight",
                description="MLP up projection",
            ),
            "model.layers.{}.mlp.down_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="model.layers.{i}.mlp.down_proj.weight",
                tensor_type="weight",
                description="MLP down projection",
            ),
            "model.layers.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="model.layers.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "model.layers.{}.post_attention_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_norm.weight",
                vllm_name="model.layers.{i}.post_attention_layernorm.weight",
                tensor_type="norm",
                description="Post-attention layer normalization",
            ),
            "model.norm.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="model.norm.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head (often tied with embeddings)",
            ),
        }
        self._arch_mappings["llama"] = mappings

    def _register_mistral_mapping(self) -> None:
        """Register Mistral tensor name mappings (same as LLaMA with sliding window)."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["mistral"] = mappings

    def _register_mixtral_mapping(self) -> None:
        """Register Mixtral tensor name mappings (MoE variant)."""
        mappings = dict(self._arch_mappings["llama"])
        # Add MoE-specific mappings
        mappings["model.layers.{}.block_sparse_moe.experts.{}.w1.weight"] = TensorMapping(
            gguf_pattern="blk.{i}.moe.experts.{e}.ffn_gate.weight",
            vllm_name="model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight",
            tensor_type="weight",
            description="MoE expert gate projection",
        )
        mappings["model.layers.{}.block_sparse_moe.experts.{}.w2.weight"] = TensorMapping(
            gguf_pattern="blk.{i}.moe.experts.{e}.ffn_down.weight",
            vllm_name="model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight",
            tensor_type="weight",
            description="MoE expert down projection",
        )
        mappings["model.layers.{}.block_sparse_moe.experts.{}.w3.weight"] = TensorMapping(
            gguf_pattern="blk.{i}.moe.experts.{e}.ffn_up.weight",
            vllm_name="model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight",
            tensor_type="weight",
            description="MoE expert up projection",
        )
        mappings["model.layers.{}.block_sparse_moe.gate.weight"] = TensorMapping(
            gguf_pattern="blk.{i}.moe.gate.weight",
            vllm_name="model.layers.{i}.block_sparse_moe.gate.weight",
            tensor_type="weight",
            description="MoE routing gate",
        )
        self._arch_mappings["mixtral"] = mappings

    def _register_gemma_mapping(self) -> None:
        """Register Gemma tensor name mappings."""
        mappings = {
            "model.embed_tokens.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="model.embed_tokens.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "model.layers.{}.self_attn.q_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_q.weight",
                vllm_name="model.layers.{i}.self_attn.q_proj.weight",
                tensor_type="weight",
                description="Self-attention Q projection",
            ),
            "model.layers.{}.self_attn.k_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_k.weight",
                vllm_name="model.layers.{i}.self_attn.k_proj.weight",
                tensor_type="weight",
                description="Self-attention K projection",
            ),
            "model.layers.{}.self_attn.v_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_v.weight",
                vllm_name="model.layers.{i}.self_attn.v_proj.weight",
                tensor_type="weight",
                description="Self-attention V projection",
            ),
            "model.layers.{}.self_attn.o_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="model.layers.{i}.self_attn.o_proj.weight",
                tensor_type="weight",
                description="Self-attention output projection",
            ),
            "model.layers.{}.mlp.gate_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_gate.weight",
                vllm_name="model.layers.{i}.mlp.gate_proj.weight",
                tensor_type="weight",
                description="MLP gate projection (SwiGLU)",
            ),
            "model.layers.{}.mlp.up_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="model.layers.{i}.mlp.up_proj.weight",
                tensor_type="weight",
                description="MLP up projection (SwiGLU)",
            ),
            "model.layers.{}.mlp.down_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="model.layers.{i}.mlp.down_proj.weight",
                tensor_type="weight",
                description="MLP down projection",
            ),
            "model.layers.{}.self_attn.q_norm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_q_norm.weight",
                vllm_name="model.layers.{i}.self_attn.q_norm.weight",
                tensor_type="norm",
                description="Q normalization (Gemma RMSNorm)",
            ),
            "model.layers.{}.self_attn.k_norm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_k_norm.weight",
                vllm_name="model.layers.{i}.self_attn.k_norm.weight",
                tensor_type="norm",
                description="K normalization (Gemma RMSNorm)",
            ),
            "model.layers.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="model.layers.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "model.norm.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="model.norm.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head (tied with embeddings)",
            ),
        }
        self._arch_mappings["gemma"] = mappings

    def _register_qwen_mapping(self) -> None:
        """Register Qwen tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["qwen"] = mappings

    def _register_phi_mapping(self) -> None:
        """Register Phi tensor name mappings."""
        mappings = {
            "model.embed_tokens.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="model.embed_tokens.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "model.layers.{}.self_attn.q_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_q.weight",
                vllm_name="model.layers.{i}.self_attn.q_proj.weight",
                tensor_type="weight",
                description="Self-attention Q projection",
            ),
            "model.layers.{}.self_attn.k_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_k.weight",
                vllm_name="model.layers.{i}.self_attn.k_proj.weight",
                tensor_type="weight",
                description="Self-attention K projection",
            ),
            "model.layers.{}.self_attn.v_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_v.weight",
                vllm_name="model.layers.{i}.self_attn.v_proj.weight",
                tensor_type="weight",
                description="Self-attention V projection",
            ),
            "model.layers.{}.self_attn.dense.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="model.layers.{i}.self_attn.dense.weight",
                tensor_type="weight",
                description="Self-attention output projection (Phi uses 'dense')",
            ),
            "model.layers.{}.mlp.fc1.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="model.layers.{i}.mlp.fc1.weight",
                tensor_type="weight",
                description="MLP up projection (Phi uses 'fc1')",
            ),
            "model.layers.{}.mlp.fc2.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="model.layers.{i}.mlp.fc2.weight",
                tensor_type="weight",
                description="MLP down projection (Phi uses 'fc2')",
            ),
            "model.layers.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="model.layers.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "model.norm.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="model.norm.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head",
            ),
        }
        self._arch_mappings["phi"] = mappings

    def _register_falcon_mapping(self) -> None:
        """Register Falcon tensor name mappings."""
        mappings = {
            "transformer.word_embeddings.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="transformer.word_embeddings.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "transformer.h.{}.self_attention.query_key_value.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_qkv.weight",
                vllm_name="transformer.h.{i}.self_attention.query_key_value.weight",
                tensor_type="weight",
                description="Falcon fused QKV projection",
            ),
            "transformer.h.{}.self_attention.dense.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="transformer.h.{i}.self_attention.dense.weight",
                tensor_type="weight",
                description="Self-attention output projection",
            ),
            "transformer.h.{}.mlp.dense_h_to_4h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="transformer.h.{i}.mlp.dense_h_to_4h.weight",
                tensor_type="weight",
                description="MLP up projection (Falcon uses dense_h_to_4h)",
            ),
            "transformer.h.{}.mlp.dense_4h_to_h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="transformer.h.{i}.mlp.dense_4h_to_h.weight",
                tensor_type="weight",
                description="MLP down projection (Falcon uses dense_4h_to_h)",
            ),
            "transformer.h.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="transformer.h.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "transformer.ln_f.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="transformer.ln_f.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head",
            ),
        }
        self._arch_mappings["falcon"] = mappings

    def _register_stablelm_mapping(self) -> None:
        """Register StableLM tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["stablelm"] = mappings

    def _register_dolly_mapping(self) -> None:
        """Register Dolly tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["dolly"] = mappings

    def _register_pythia_mapping(self) -> None:
        """Register Pythia tensor name mappings."""
        mappings = {
            "gpt_neox.embed_in.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="gpt_neox.embed_in.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "gpt_neox.layers.{}.attention.query_key_value.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_qkv.weight",
                vllm_name="gpt_neox.layers.{i}.attention.query_key_value.weight",
                tensor_type="weight",
                description="Fused QKV projection",
            ),
            "gpt_neox.layers.{}.attention.dense.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="gpt_neox.layers.{i}.attention.dense.weight",
                tensor_type="weight",
                description="Attention output projection",
            ),
            "gpt_neox.layers.{}.mlp.dense_h_to_4h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight",
                tensor_type="weight",
                description="MLP up projection",
            ),
            "gpt_neox.layers.{}.mlp.dense_4h_to_h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight",
                tensor_type="weight",
                description="MLP down projection",
            ),
            "gpt_neox.layers.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="gpt_neox.layers.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "gpt_neox.layers.{}.post_attention_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_norm.weight",
                vllm_name="gpt_neox.layers.{i}.post_attention_layernorm.weight",
                tensor_type="norm",
                description="Post-attention layer normalization",
            ),
            "gpt_neox.final_layer_norm.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="gpt_neox.final_layer_norm.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "embed_out.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="embed_out.weight",
                tensor_type="output",
                description="Output projection (Pythia uses embed_out)",
            ),
        }
        self._arch_mappings["pythia"] = mappings

    def _register_bloom_mapping(self) -> None:
        """Register BLOOM tensor name mappings."""
        mappings = {
            "word_embeddings.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="word_embeddings.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "h.{}.self_attention.query_key_value.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_qkv.weight",
                vllm_name="h.{i}.self_attention.query_key_value.weight",
                tensor_type="weight",
                description="Fused QKV projection",
            ),
            "h.{}.self_attention.dense.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="h.{i}.self_attention.dense.weight",
                tensor_type="weight",
                description="Attention output projection",
            ),
            "h.{}.mlp.dense_h_to_4h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="h.{i}.mlp.dense_h_to_4h.weight",
                tensor_type="weight",
                description="MLP up projection",
            ),
            "h.{}.mlp.dense_4h_to_h.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="h.{i}.mlp.dense_4h_to_h.weight",
                tensor_type="weight",
                description="MLP down projection",
            ),
            "h.{}.input_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_norm.weight",
                vllm_name="h.{i}.input_layernorm.weight",
                tensor_type="norm",
                description="Input layer normalization",
            ),
            "h.{}.post_attention_layernorm.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_norm.weight",
                vllm_name="h.{i}.post_attention_layernorm.weight",
                tensor_type="norm",
                description="Post-attention layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head",
            ),
        }
        self._arch_mappings["bloom"] = mappings

    def _register_deepseek_mapping(self) -> None:
        """Register DeepSeek tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        # DeepSeek uses similar naming to LLaMA
        self._arch_mappings["deepseek"] = mappings

    def _register_yi_mapping(self) -> None:
        """Register Yi tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["yi"] = mappings

    def _register_zephyr_mapping(self) -> None:
        """Register Zephyr tensor name mappings."""
        mappings = dict(self._arch_mappings["mistral"])
        self._arch_mappings["zephyr"] = mappings

    def _register_tinyllama_mapping(self) -> None:
        """Register TinyLlama tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["tinyllama"] = mappings

    def _register_olmo_mapping(self) -> None:
        """Register OLMo tensor name mappings."""
        mappings = {
            "model.embed_tokens.weight": TensorMapping(
                gguf_pattern="token_embd",
                vllm_name="model.embed_tokens.weight",
                tensor_type="embedding",
                description="Token embedding table",
            ),
            "model.layers.{}.self_attn.q_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_q.weight",
                vllm_name="model.layers.{i}.self_attn.q_proj.weight",
                tensor_type="weight",
                description="Self-attention Q projection",
            ),
            "model.layers.{}.self_attn.k_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_k.weight",
                vllm_name="model.layers.{i}.self_attn.k_proj.weight",
                tensor_type="weight",
                description="Self-attention K projection",
            ),
            "model.layers.{}.self_attn.v_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_v.weight",
                vllm_name="model.layers.{i}.self_attn.v_proj.weight",
                tensor_type="weight",
                description="Self-attention V projection",
            ),
            "model.layers.{}.self_attn.o_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.attn_output.weight",
                vllm_name="model.layers.{i}.self_attn.o_proj.weight",
                tensor_type="weight",
                description="Self-attention output projection",
            ),
            "model.layers.{}.mlp.gate_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_gate.weight",
                vllm_name="model.layers.{i}.mlp.gate_proj.weight",
                tensor_type="weight",
                description="MLP gate projection",
            ),
            "model.layers.{}.mlp.up_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_up.weight",
                vllm_name="model.layers.{i}.mlp.up_proj.weight",
                tensor_type="weight",
                description="MLP up projection",
            ),
            "model.layers.{}.mlp.down_proj.weight": TensorMapping(
                gguf_pattern="blk.{i}.ffn_down.weight",
                vllm_name="model.layers.{i}.mlp.down_proj.weight",
                tensor_type="weight",
                description="MLP down projection",
            ),
            "model.norm.weight": TensorMapping(
                gguf_pattern="output_norm.weight",
                vllm_name="model.norm.weight",
                tensor_type="norm",
                description="Final layer normalization",
            ),
            "lm_head.weight": TensorMapping(
                gguf_pattern="output.weight",
                vllm_name="lm_head.weight",
                tensor_type="output",
                description="Language model head",
            ),
        }
        self._arch_mappings["olmo"] = mappings

    def _register_internlm_mapping(self) -> None:
        """Register InternLM tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["internlm"] = mappings

    def _register_baichuan_mapping(self) -> None:
        """Register Baichuan tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["baichuan"] = mappings

    def _register_xverse_mapping(self) -> None:
        """Register XVERSE tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["xverse"] = mappings

    def _register_command_r_mapping(self) -> None:
        """Register Command-R tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["command-r"] = mappings

    def _register_codellama_mapping(self) -> None:
        """Register CodeLlama tensor name mappings."""
        mappings = dict(self._arch_mappings["llama"])
        self._arch_mappings["codellama"] = mappings

    def get_mapping(
        self,
        architecture: str,
        gguf_tensor_name: str,
        layer_index: Optional[int] = None,
        expert_index: Optional[int] = None,
    ) -> Optional[TensorMapping]:
        """
        Get the vLLM tensor name for a GGUF tensor.

        Args:
            architecture: Model architecture name (e.g. "llama", "mistral").
            gguf_tensor_name: GGUF tensor name pattern.
            layer_index: Layer index for per-layer tensors.
            expert_index: Expert index for MoE tensors.

        Returns:
            TensorMapping if found, None otherwise.
        """
        arch_mappings = self._arch_mappings.get(architecture)
        if not arch_mappings:
            logger.warning("No tensor mapping registered for architecture: %s", architecture)
            return None

        # Try exact match first
        if gguf_tensor_name in arch_mappings:
            return arch_mappings[gguf_tensor_name]

        # Try pattern matching with layer/expert substitution
        for pattern, mapping in arch_mappings.items():
            if "{i}" in pattern:
                if layer_index is None:
                    continue
                vllm_name = pattern.format(i=layer_index, e=expert_index or 0)
                if gguf_tensor_name == vllm_name:
                    return mapping

        return None

    def map_all_tensors(
        self,
        architecture: str,
        gguf_tensor_names: List[str],
        num_layers: int,
        num_experts: Optional[int] = None,
    ) -> Dict[str, str]:
        """
        Map all GGUF tensor names to vLLM tensor names.

        Args:
            architecture: Model architecture name.
            gguf_tensor_names: List of GGUF tensor names.
            num_layers: Number of transformer layers.
            num_experts: Number of MoE experts (if applicable).

        Returns:
            Dictionary mapping GGUF names to vLLM names.
        """
        result = {}
        arch_mappings = self._arch_mappings.get(architecture, {})

        for gguf_name in gguf_tensor_names:
            # Try to find a matching pattern
            matched = False
            for pattern, mapping in arch_mappings.items():
                if "{i}" in pattern:
                    for layer_idx in range(num_layers):
                        vllm_name = pattern.format(i=layer_idx, e=0)
                        if gguf_name == vllm_name:
                            result[gguf_name] = mapping.vllm_name
                            matched = True
                            break
                    if matched:
                        break
                elif "{e}" in pattern and num_experts:
                    for expert_idx in range(num_experts):
                        vllm_name = pattern.format(i=0, e=expert_idx)
                        if gguf_name == vllm_name:
                            result[gguf_name] = mapping.vllm_name
                            matched = True
                            break
                    if matched:
                        break
                elif gguf_name == pattern:
                    result[gguf_name] = mapping.vllm_name
                    matched = True
                    break

            if not matched:
                # Keep original name if no mapping found
                result[gguf_name] = gguf_name
                logger.debug("No mapping found for %s in architecture %s", gguf_name, architecture)

        return result

    def get_supported_architectures(self) -> List[str]:
        """Get all architectures with registered tensor mappings."""
        return list(self._arch_mappings.keys())

    def has_mapping(self, architecture: str) -> bool:
        """Check if tensor mappings exist for an architecture."""
        return architecture in self._arch_mappings
