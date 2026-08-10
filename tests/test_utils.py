"""Tests for vllm-xpu-gguf-plugin utility modules."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from vllm_xpu_gguf_plugin.utils import (
    LRUCache,
    normalize_model_id,
    parse_model_size,
    format_model_size,
    load_json,
    save_json,
    compute_sha256,
)
from vllm_xpu_gguf_plugin.config import PluginConfig
from vllm_xpu_gguf_plugin.quantization import QuantFormat, QuantizationDetector
from vllm_xpu_gguf_plugin.kernel_selector import KernelSelector, KernelSpec
from vllm_xpu_gguf_plugin.xpu_detector import XPUDetector, XMUCapabilities
from vllm_xpu_gguf_plugin.tensor_mapper import TensorMapper
from vllm_xpu_gguf_plugin.weight_loader import GGUFWeightLoader
from vllm_xpu_gguf_plugin.registry import ModelRegistry, RegistryEntry


class TestLRUCache(unittest.TestCase):
    """Test LRUCache implementation."""

    def test_basic_operations(self):
        cache = LRUCache(maxsize=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.get("c"), 3)

    def test_eviction(self):
        cache = LRUCache(maxsize=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)  # Should evict "a"
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.get("c"), 3)
        self.assertEqual(cache.get("d"), 4)

    def test_ttl_expiry(self):
        cache = LRUCache(maxsize=10, ttl=0.1)  # 100ms TTL
        cache.set("key", "value")
        self.assertEqual(cache.get("key"), "value")
        # Wait for TTL to expire
        import time
        time.sleep(0.15)
        self.assertIsNone(cache.get("key"))

    def test_clear(self):
        cache = LRUCache(maxsize=10)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.clear()
        self.assertIsNone(cache.get("a"))
        self.assertIsNone(cache.get("b"))
        self.assertEqual(len(cache), 0)

    def test_contains(self):
        cache = LRUCache(maxsize=10)
        cache.set("key", "value")
        self.assertIn("key", cache)
        self.assertNotIn("nonexistent", cache)

    def test_len(self):
        cache = LRUCache(maxsize=10)
        self.assertEqual(len(cache), 0)
        cache.set("a", 1)
        self.assertEqual(len(cache), 1)
        cache.set("b", 2)
        self.assertEqual(len(cache), 2)

    def test_iteration(self):
        cache = LRUCache(maxsize=10)
        cache.set("a", 1)
        cache.set("b", 2)
        keys = list(cache)
        self.assertEqual(len(keys), 2)
        self.assertIn("a", keys)
        self.assertIn("b", keys)


class TestNormalizeModelId(unittest.TestCase):
    """Test model ID normalization."""

    def test_normalize_basic(self):
        self.assertEqual(normalize_model_id("meta-llama/Llama-2-7b-hf"), "meta-llama/Llama-2-7b-hf")

    def test_normalize_with_gguf_suffix(self):
        self.assertEqual(
            normalize_model_id("TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf"),
            "TheBloke/Llama-2-7B-GGUF"
        )

    def test_normalize_with_path(self):
        self.assertEqual(
            normalize_model_id("org/model/path/file.gguf"),
            "org/model/path"
        )


class TestParseModelSize(unittest.TestCase):
    """Test model size parsing."""

    def test_parse_gb(self):
        self.assertAlmostEqual(parse_model_size("4.5 GB"), 4.5)

    def test_parse_mb(self):
        self.assertAlmostEqual(parse_model_size("4500 MB"), 4.39)

    def test_parse_bytes(self):
        self.assertAlmostEqual(parse_model_size("4500000000 bytes"), 4.19)

    def test_parse_none(self):
        self.assertIsNone(parse_model_size(None))

    def test_parse_invalid(self):
        self.assertIsNone(parse_model_size("invalid"))


class TestFormatModelSize(unittest.TestCase):
    """Test model size formatting."""

    def test_format_gb(self):
        self.assertEqual(format_model_size(4.5), "4.5 GB")

    def test_format_mb(self):
        self.assertEqual(format_model_size(0.5), "500 MB")

    def test_format_bytes(self):
        self.assertEqual(format_model_size(0.001), "1 MB")


class TestLoadSaveJson(unittest.TestCase):
    """Test JSON load/save utilities."""

    def test_save_and_load(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            data = {"key": "value", "number": 42}
            save_json(data, temp_path)
            loaded = load_json(temp_path)
            self.assertEqual(loaded, data)
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent(self):
        result = load_json("/nonexistent/path.json")
        self.assertEqual(result, {})

    def test_save_empty_dict(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        try:
            save_json({}, temp_path)
            loaded = load_json(temp_path)
            self.assertEqual(loaded, {})
        finally:
            os.unlink(temp_path)


class TestComputeSha256(unittest.TestCase):
    """Test SHA256 computation."""

    def test_compute_sha256(self):
        result = compute_sha256(b"hello world")
        self.assertEqual(result, "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9")

    def test_compute_sha256_empty(self):
        result = compute_sha256(b"")
        self.assertEqual(result, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")


class TestPluginConfig(unittest.TestCase):
    """Test PluginConfig dataclass."""

    def test_default_config(self):
        config = PluginConfig()
        self.assertEqual(config.cache_ttl, 3600)
        self.assertTrue(config.auto_discover)
        self.assertEqual(config.xmx_cores, 128)

    def test_from_dict(self):
        data = {
            "cache_ttl": 7200,
            "auto_discover": False,
            "xmx_cores": 256,
        }
        config = PluginConfig.from_dict(data)
        self.assertEqual(config.cache_ttl, 7200)
        self.assertFalse(config.auto_discover)
        self.assertEqual(config.xmx_cores, 256)

    def test_to_dict(self):
        config = PluginConfig()
        d = config.to_dict()
        self.assertIn("cache_ttl", d)
        self.assertIn("auto_discover", d)
        self.assertIn("xmx_cores", d)


class TestQuantizationFormat(unittest.TestCase):
    """Test QuantizationFormat enum."""

    def test_all_formats_defined(self):
        formats = list(QuantizationFormat)
        self.assertGreater(len(formats), 15)

    def test_format_properties(self):
        q4 = QuantizationFormat.Q4_K_M
        self.assertEqual(q4.name, "Q4_K_M")
        self.assertEqual(q4.bits, 4)
        self.assertTrue(q4.is_quantized)

    def test_fp_format(self):
        fp16 = QuantizationFormat.FP16
        self.assertEqual(fp16.name, "FP16")
        self.assertEqual(fp16.bits, 16)
        self.assertFalse(fp16.is_quantized)


class TestQuantizationDetector(unittest.TestCase):
    """Test QuantizationDetector class."""

    def setUp(self):
        self.detector = QuantizationDetector()

    def test_detect_q4_k_m(self):
        q = self.detector.detect_quantization(["gguf", "q4_k_m"])
        self.assertEqual(q, "Q4_K_M")

    def test_detect_q8_0(self):
        q = self.detector.detect_quantization(["gguf", "q8_0"])
        self.assertEqual(q, "Q8_0")

    def test_detect_fp16(self):
        q = self.detector.detect_quantization(["gguf", "fp16"])
        self.assertEqual(q, "FP16")

    def test_detect_no_quantization(self):
        q = self.detector.detect_quantization(["text-generation"])
        self.assertIsNone(q)

    def test_detect_from_model_id(self):
        q = self.detector.detect_quantization_from_model_id(
            "TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf"
        )
        self.assertEqual(q, "Q4_K_M")


class TestKernelSelector(unittest.TestCase):
    """Test KernelSelector class."""

    def setUp(self):
        self.selector = KernelSelector()

    def test_select_kernel_llama_q4(self):
        config = KernelConfig(
            architecture="llama",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)
        self.assertIn("name", kernel)
        self.assertIn("xmx", kernel["name"].lower())

    def test_select_kernel_mistral_q8(self):
        config = KernelConfig(
            architecture="mistral",
            quantization="Q8_0",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_falcon_fp16(self):
        config = KernelConfig(
            architecture="falcon",
            quantization="FP16",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_deepseek_q4(self):
        config = KernelConfig(
            architecture="deepseek",
            quantization="Q4_K_M",
            xmx_cores=256,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_gemma_q4(self):
        config = KernelConfig(
            architecture="gemma",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_qwen_q8(self):
        config = KernelConfig(
            architecture="qwen",
            quantization="Q8_0",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_phi_q4(self):
        config = KernelConfig(
            architecture="phi",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_mixtral_q4(self):
        config = KernelConfig(
            architecture="mixtral",
            quantization="Q4_K_M",
            xmx_cores=256,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_yi_q4(self):
        config = KernelConfig(
            architecture="yi",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_zephyr_q4(self):
        config = KernelConfig(
            architecture="zephyr",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_tinyllama_q4(self):
        config = KernelConfig(
            architecture="tinyllama",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_olmo_q4(self):
        config = KernelConfig(
            architecture="olmo",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_internlm_q4(self):
        config = KernelConfig(
            architecture="internlm",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_baichuan_q4(self):
        config = KernelConfig(
            architecture="baichuan",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_xverse_q4(self):
        config = KernelConfig(
            architecture="xverse",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_command_r_q4(self):
        config = KernelConfig(
            architecture="command-r",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_codellama_q4(self):
        config = KernelConfig(
            architecture="codellama",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_stablelm_q4(self):
        config = KernelConfig(
            architecture="stablelm",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_dolly_q4(self):
        config = KernelConfig(
            architecture="dolly",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_pythia_q4(self):
        config = KernelConfig(
            architecture="pythia",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_select_kernel_bloom_q4(self):
        config = KernelConfig(
            architecture="bloom",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)

    def test_kernel_config_creation(self):
        config = KernelConfig(
            architecture="llama",
            quantization="Q4_K_M",
            xmx_cores=128,
        )
        self.assertEqual(config.architecture, "llama")
        self.assertEqual(config.quantization, "Q4_K_M")
        self.assertEqual(config.xmx_cores, 128)


class TestXPUDetector(unittest.TestCase):
    """Test XPUDetector class."""

    @patch('subprocess.run')
    def test_detect_xpu(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="Intel Arc Pro B60\n")
        detector = XPUDetector()
        device = detector.detect_xpu()
        self.assertIsNotNone(device)
        self.assertEqual(device.name, "Intel Arc Pro B60")

    @patch('subprocess.run')
    def test_no_xpu_detected(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="")
        detector = XPUDetector()
        device = detector.detect_xpu()
        self.assertIsNone(device)

    @patch('subprocess.run')
    def test_b70_detection(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="Intel Arc Pro B70\n")
        detector = XPUDetector()
        device = detector.detect_xpu()
        self.assertIsNotNone(device)
        self.assertEqual(device.name, "Intel Arc Pro B70")


class TestTensorMapper(unittest.TestCase):
    """Test TensorMapper class."""

    def setUp(self):
        self.mapper = TensorMapper()

    def test_map_llama_tensor(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("llama", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("q_proj", vllm_key)

    def test_map_mistral_tensor(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("mistral", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("q_proj", vllm_key)

    def test_map_gemma_tensor(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("gemma", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("q_proj", vllm_key)

    def test_map_qwen_tensor(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("qwen", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("q_proj", vllm_key)

    def test_map_phi_tensor(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("phi", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("q_proj", vllm_key)

    def test_map_falcon_tensor(self):
        gguf_key = "transformer.h.0.self_attention.query_key_value.weight"
        vllm_key = self.mapper.map_tensor("falcon", gguf_key)
        self.assertIsNotNone(vllm_key)
        self.assertIn("query_key_value", vllm_key)

    def test_map_unknown_architecture(self):
        gguf_key = "model.layers.0.self_attn.q_proj.weight"
        vllm_key = self.mapper.map_tensor("unknown", gguf_key)
        self.assertIsNone(vllm_key)


class TestModelRegistry(unittest.TestCase):
    """Test ModelRegistry class."""

    def setUp(self):
        self.registry = ModelRegistry()

    def test_add_and_get_model(self):
        entry = RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        )
        self.registry.add_model(entry)
        result = self.registry.get_model("meta-llama/Llama-2-7b-hf")
        self.assertIsNotNone(result)
        self.assertEqual(result.architecture, "llama")

    def test_get_models_by_architecture(self):
        self.registry.add_model(RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        ))
        self.registry.add_model(RegistryEntry(
            model_id="mistralai/Mistral-7B-v0.1",
            architecture="mistral",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        ))
        llama_models = self.registry.get_models_by_architecture("llama")
        self.assertEqual(len(llama_models), 1)

    def test_get_compatible_models(self):
        self.registry.add_model(RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        ))
        self.registry.add_model(RegistryEntry(
            model_id="unknown/model",
            architecture="unknown",
            quantization="unknown",
            size_gb=1.0,
            status="unknown",
            xmx_optimized=False,
        ))
        compatible = self.registry.get_compatible_models()
        self.assertEqual(len(compatible), 1)

    def test_get_statistics(self):
        self.registry.add_model(RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        ))
        self.registry.add_model(RegistryEntry(
            model_id="unknown/model",
            architecture="unknown",
            quantization="unknown",
            size_gb=1.0,
            status="unknown",
            xmx_optimized=False,
        ))
        stats = self.registry.get_statistics()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["compatible"], 1)
        self.assertEqual(stats["unknown"], 1)

    def test_remove_model(self):
        self.registry.add_model(RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        ))
        self.registry.remove_model("meta-llama/Llama-2-7b-hf")
        self.assertEqual(len(self.registry._models), 0)


class TestGGUFWeightLoader(unittest.TestCase):
    """Test GGUFWeightLoader class."""

    def test_loader_creation(self):
        loader = GGUFWeightLoader()
        self.assertIsNotNone(loader)

    def test_loader_with_config(self):
        config = PluginConfig()
        loader = GGUFWeightLoader(config=config)
        self.assertIsNotNone(loader)


if __name__ == "__main__":
    unittest.main()
