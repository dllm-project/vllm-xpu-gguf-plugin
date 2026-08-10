"""Tests for vllm-xpu-gguf-plugin architecture detection and mapping."""

import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from vllm_xpu_gguf_plugin.architecture import (
    ArchitectureMapper,
    ArchitectureConfig,
    AttentionType,
    PositionEmbedding,
    ActivationFunction,
)


class TestArchitectureConfig(unittest.TestCase):
    """Test ArchitectureConfig dataclass."""

    def test_default_config(self):
        config = ArchitectureConfig()
        self.assertEqual(config.attention_type, AttentionType.GQA)
        self.assertEqual(config.position_embedding, PositionEmbedding.ROPE)
        self.assertEqual(config.activation, ActivationFunction.SILU)
        self.assertFalse(config.is_moe)
        self.assertFalse(config.is_ssm)
        self.assertFalse(config.is_rnncell)

    def test_config_from_dict(self):
        data = {
            "attention_type": "GQA",
            "position_embedding": "ROPE",
            "activation": "SWIGLU",
            "hidden_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "intermediate_size": 24576,
            "vocab_size": 256000,
            "max_position_embeddings": 8192,
            "rope_theta": 10000.0,
            "rope_scaling": None,
            "tie_word_embeddings": True,
            "use_bias": False,
            "rms_norm_eps": 1e-6,
            "sliding_window": None,
            "num_experts": None,
            "num_experts_per_tok": None,
            "moe_intermediate_size": None,
            "ssm_ratio": None,
            "is_moe": False,
            "is_ssm": False,
            "is_rnncell": False,
            "supported_quantizations": ["Q4_0", "Q8_0", "FP16"],
            "xmx_optimized": True,
            "notes": "Test config",
        }
        config = ArchitectureConfig.from_dict(data)
        self.assertEqual(config.hidden_size, 3072)
        self.assertEqual(config.num_hidden_layers, 28)
        self.assertEqual(config.activation, ActivationFunction.SWIGLU)
        self.assertTrue(config.tie_word_embeddings)
        self.assertEqual(config.sliding_window, 4096)  # Default for Gemma
        self.assertEqual(len(config.supported_quantizations), 3)


class TestArchitectureMapper(unittest.TestCase):
    """Test ArchitectureMapper class."""

    def setUp(self):
        self.mapper = ArchitectureMapper()

    def test_register_architecture(self):
        config = ArchitectureConfig(
            attention_type=AttentionType.GQA,
            position_embedding=PositionEmbedding.ROPE,
            activation=ActivationFunction.SILU,
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=32,
            intermediate_size=11008,
            vocab_size=32000,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            rope_scaling=None,
            tie_word_embeddings=False,
            use_bias=False,
            rms_norm_eps=1e-5,
            sliding_window=None,
            num_experts=None,
            num_experts_per_tok=None,
            moe_intermediate_size=None,
            ssm_ratio=None,
            is_moe=False,
            is_ssm=False,
            is_rnncell=False,
            supported_quantizations=["Q4_0", "Q8_0", "FP16"],
            xmx_optimized=True,
            notes="Test",
        )
        self.mapper.register_architecture("test_arch", config)
        self.assertIn("test_arch", self.mapper._architectures)

    def test_detect_architecture_from_config(self):
        config_data = {
            "architectures": ["LlamaForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "llama")

    def test_detect_architecture_from_tags(self):
        tags = ["llama", "llama-2", "text-generation"]
        arch = self.mapper.detect_architecture(tags=tags)
        self.assertEqual(arch, "llama")

    def test_detect_architecture_mistral(self):
        config_data = {
            "architectures": ["MistralForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "mistral")

    def test_detect_architecture_mixtral(self):
        config_data = {
            "architectures": ["MixtralForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "mixtral")

    def test_detect_architecture_gemma(self):
        config_data = {
            "architectures": ["GemmaForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "gemma")

    def test_detect_architecture_qwen(self):
        config_data = {
            "architectures": ["QwenForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "qwen")

    def test_detect_architecture_phi(self):
        config_data = {
            "architectures": ["PhiForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "phi")

    def test_detect_architecture_falcon(self):
        config_data = {
            "architectures": ["FalconForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "falcon")

    def test_detect_architecture_deepseek(self):
        config_data = {
            "architectures": ["DeepseekForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "deepseek")

    def test_detect_architecture_unknown(self):
        config_data = {
            "architectures": ["UnknownModelForCausalLM"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertIsNone(arch)

    def test_get_architecture_config(self):
        config = self.mapper.get_architecture_config("llama")
        self.assertIsNotNone(config)
        self.assertEqual(config.hidden_size, 4096)
        self.assertEqual(config.num_hidden_layers, 32)

    def test_get_architecture_config_unknown(self):
        config = self.mapper.get_architecture_config("nonexistent")
        self.assertIsNone(config)

    def test_is_supported_architecture(self):
        self.assertTrue(self.mapper.is_supported_architecture("llama"))
        self.assertTrue(self.mapper.is_supported_architecture("mistral"))
        self.assertFalse(self.mapper.is_supported_architecture("nonexistent"))

    def test_get_supported_architectures(self):
        archs = self.mapper.get_supported_architectures()
        self.assertIn("llama", archs)
        self.assertIn("mistral", archs)
        self.assertIn("mixtral", archs)
        self.assertIn("gemma", archs)
        self.assertIn("qwen", archs)
        self.assertIn("phi", archs)
        self.assertIn("falcon", archs)
        self.assertIn("deepseek", archs)
        self.assertIn("yi", archs)
        self.assertIn("zephyr", archs)
        self.assertIn("tinyllama", archs)
        self.assertIn("olmo", archs)
        self.assertIn("internlm", archs)
        self.assertIn("baichuan", archs)
        self.assertIn("xverse", archs)
        self.assertIn("command-r", archs)
        self.assertIn("codellama", archs)
        self.assertIn("stablelm", archs)
        self.assertIn("dolly", archs)
        self.assertIn("pythia", archs)
        self.assertIn("bloom", archs)
        self.assertEqual(len(archs), 22)

    def test_is_moe_architecture(self):
        self.assertTrue(self.mapper.is_moe_architecture("mixtral"))
        self.assertFalse(self.mapper.is_moe_architecture("llama"))

    def test_is_ssm_architecture(self):
        self.assertFalse(self.mapper.is_ssm_architecture("llama"))
        self.assertFalse(self.mapper.is_ssm_architecture("mistral"))

    def test_is_rnncell_architecture(self):
        self.assertFalse(self.mapper.is_rnncell_architecture("llama"))

    def test_get_attention_type(self):
        self.assertEqual(
            self.mapper.get_attention_type("llama"),
            AttentionType.GQA,
        )
        self.assertEqual(
            self.mapper.get_attention_type("falcon"),
            AttentionType.GQA,
        )

    def test_get_position_embedding(self):
        self.assertEqual(
            self.mapper.get_position_embedding("llama"),
            PositionEmbedding.ROPE,
        )
        self.assertEqual(
            self.mapper.get_position_embedding("falcon"),
            PositionEmbedding.ALIBI,
        )

    def test_get_activation(self):
        self.assertEqual(
            self.mapper.get_activation("llama"),
            ActivationFunction.SILU,
        )
        self.assertEqual(
            self.mapper.get_activation("gemma"),
            ActivationFunction.SWIGLU,
        )

    def test_get_supported_quantizations(self):
        quantizations = self.mapper.get_supported_quantizations("llama")
        self.assertIn("Q4_0", quantizations)
        self.assertIn("Q8_0", quantizations)
        self.assertIn("FP16", quantizations)
        self.assertIn("BF16", quantizations)
        self.assertIn("FP32", quantizations)

    def test_get_supported_quantizations_unknown(self):
        quantizations = self.mapper.get_supported_quantizations("nonexistent")
        self.assertEqual(quantizations, [])

    def test_is_xmx_optimized(self):
        self.assertTrue(self.mapper.is_xmx_optimized("llama"))
        self.assertTrue(self.mapper.is_xmx_optimized("mistral"))
        self.assertFalse(self.mapper.is_xmx_optimized("falcon"))

    def test_load_from_json(self):
        mapper = ArchitectureMapper()
        json_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 'configs', 'architecture_map.json'
        )
        if os.path.exists(json_path):
            mapper.load_from_json(json_path)
            self.assertTrue(mapper.is_supported_architecture("llama"))
            self.assertTrue(mapper.is_supported_architecture("mistral"))


class TestArchitectureDetectionEdgeCases(unittest.TestCase):
    """Test edge cases in architecture detection."""

    def setUp(self):
        self.mapper = ArchitectureMapper()

    def test_empty_config(self):
        arch = self.mapper.detect_architecture({})
        self.assertIsNone(arch)

    def test_empty_tags(self):
        arch = self.mapper.detect_architecture(tags=[])
        self.assertIsNone(arch)

    def test_config_with_architectures_key(self):
        config_data = {
            "architectures": ["LlamaForCausalLM", "SomeOtherModel"],
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "llama")

    def test_tags_with_multiple_arch_tags(self):
        tags = ["llama", "text-generation", "llama-2"]
        arch = self.mapper.detect_architecture(tags=tags)
        self.assertEqual(arch, "llama")

    def test_config_with_rope_scaling(self):
        config_data = {
            "architectures": ["LlamaForCausalLM"],
            "rope_scaling": {"type": "linear", "factor": 2.0},
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "llama")

    def test_config_with_sliding_window(self):
        config_data = {
            "architectures": ["MistralForCausalLM"],
            "sliding_window": 4096,
        }
        arch = self.mapper.detect_architecture(config_data)
        self.assertEqual(arch, "mistral")


if __name__ == "__main__":
    unittest.main()
