"""Tests for vllm-xpu-gguf-plugin model discovery and compatibility."""

import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from vllm_xpu_gguf_plugin.model_discovery import (
    ModelDiscovery,
    ModelInfo,
    DiscoveryResult,
    DiscoveryStrategy,
    ModelStatus,
    HuggingFaceAPIClient,
)
from vllm_xpu_gguf_plugin.architecture import ArchitectureMapper
from vllm_xpu_gguf_plugin.quantization import QuantizationDetector, QuantFormat
from vllm_xpu_gguf_plugin.registry import ModelRegistry, RegistryEntry
from vllm_xpu_gguf_plugin.xpu_detector import XPUDetector, XMUCapabilities
from vllm_xpu_gguf_plugin.kernel_selector import KernelSelector, KernelSpec


class TestModelInfo(unittest.TestCase):
    """Test ModelInfo dataclass."""

    def test_model_info_creation(self):
        info = ModelInfo(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status=ModelStatus.COMPATIBLE,
        )
        self.assertEqual(info.model_id, "meta-llama/Llama-2-7b-hf")
        self.assertEqual(info.architecture, "llama")
        self.assertEqual(info.quantization, "Q4_K_M")
        self.assertEqual(info.size_gb, 4.0)
        self.assertEqual(info.status, ModelStatus.COMPATIBLE)

    def test_model_info_to_dict(self):
        info = ModelInfo(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status=ModelStatus.COMPATIBLE,
        )
        d = info.to_dict()
        self.assertEqual(d["model_id"], "meta-llama/Llama-2-7b-hf")
        self.assertEqual(d["architecture"], "llama")
        self.assertEqual(d["quantization"], "Q4_K_M")
        self.assertEqual(d["size_gb"], 4.0)
        self.assertEqual(d["status"], "compatible")


class TestDiscoveryResult(unittest.TestCase):
    """Test DiscoveryResult dataclass."""

    def test_discovery_result_creation(self):
        result = DiscoveryResult(
            total_found=100,
            compatible=50,
            incompatible=30,
            unknown=20,
            models=[],
            search_time_ms=1500,
        )
        self.assertEqual(result.total_found, 100)
        self.assertEqual(result.compatible, 50)
        self.assertEqual(result.incompatible, 30)
        self.assertEqual(result.unknown, 20)
        self.assertEqual(len(result.models), 0)
        self.assertEqual(result.search_time_ms, 1500)


class TestModelDiscovery(unittest.TestCase):
    """Test ModelDiscovery class."""

    def setUp(self):
        self.discovery = ModelDiscovery()

    def test_discovery_creation(self):
        self.assertIsNotNone(self.discovery)
        self.assertEqual(self.discovery.strategy, DiscoveryStrategy.HYBRID)
        self.assertEqual(self.discovery.cache_ttl, 3600)

    def test_detect_architecture_from_model_id(self):
        # Test detection from model ID patterns
        arch = self.discovery._detect_architecture_from_model_id("meta-llama/Llama-2-7b-hf")
        self.assertEqual(arch, "llama")

        arch = self.discovery._detect_architecture_from_model_id("mistralai/Mistral-7B-v0.1")
        self.assertEqual(arch, "mistral")

        arch = self.discovery._detect_architecture_from_model_id("Qwen/Qwen-7B")
        self.assertEqual(arch, "qwen")

        arch = self.discovery._detect_architecture_from_model_id("microsoft/phi-2")
        self.assertEqual(arch, "phi")

    def test_detect_architecture_from_tags(self):
        tags = ["llama", "text-generation", "llama-2"]
        arch = self.discovery._detect_architecture_from_tags(tags)
        self.assertEqual(arch, "llama")

        tags = ["mistral", "text-generation"]
        arch = self.discovery._detect_architecture_from_tags(tags)
        self.assertEqual(arch, "mistral")

    def test_detect_quantization_from_tags(self):
        tags = ["gguf", "q4_k_m", "quantized"]
        q = self.discovery._detect_quantization_from_tags(tags)
        self.assertEqual(q, "Q4_K_M")

        tags = ["gguf", "q8_0", "quantized"]
        q = self.discovery._detect_quantization_from_tags(tags)
        self.assertEqual(q, "Q8_0")

        tags = ["gguf", "fp16"]
        q = self.discovery._detect_quantization_from_tags(tags)
        self.assertEqual(q, "FP16")

    def test_detect_quantization_from_model_id(self):
        q = self.discovery._detect_quantization_from_model_id("TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf")
        self.assertEqual(q, "Q4_K_M")

        q = self.discovery._detect_quantization_from_model_id("TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q8_0.gguf")
        self.assertEqual(q, "Q8_0")

    def test_parse_model_data(self):
        data = {
            "id": "meta-llama/Llama-2-7b-hf",
            "tags": ["llama", "text-generation", "gguf", "q4_k_m"],
            "pipeline_tag": "text-generation",
            "likes": 5000,
            "downloads": 100000,
            "private": False,
        }
        info = self.discovery._parse_model_data(data)
        self.assertEqual(info.model_id, "meta-llama/Llama-2-7b-hf")
        self.assertEqual(info.architecture, "llama")
        self.assertEqual(info.quantization, "Q4_K_M")

    def test_build_search_terms(self):
        terms = self.discovery._build_search_terms()
        self.assertIsInstance(terms, list)
        self.assertGreater(len(terms), 0)
        # Should contain common architecture terms
        self.assertTrue(any("llama" in t.lower() for t in terms))
        self.assertTrue(any("mistral" in t.lower() for t in terms))

    @patch('vllm_xpu_gguf_plugin.model_discovery.HuggingFaceAPIClient.search_models')
    def test_discover_models(self, mock_search):
        mock_search.return_value = [
            {
                "id": "meta-llama/Llama-2-7b-hf",
                "tags": ["llama", "text-generation", "gguf", "q4_k_m"],
                "pipeline_tag": "text-generation",
                "likes": 5000,
                "downloads": 100000,
                "private": False,
            }
        ]
        result = self.discovery.discover_models()
        self.assertIsInstance(result, DiscoveryResult)
        self.assertEqual(result.total_found, 1)
        self.assertEqual(len(result.models), 1)
        self.assertEqual(result.models[0].model_id, "meta-llama/Llama-2-7b-hf")


class TestModelDiscoveryStrategies(unittest.TestCase):
    """Test different discovery strategies."""

    def setUp(self):
        self.mapper = ArchitectureMapper()

    def test_full_catalog_strategy(self):
        discovery = ModelDiscovery(strategy=DiscoveryStrategy.FULL_CATALOG)
        terms = discovery._build_search_terms()
        # Full catalog should search broadly
        self.assertGreater(len(terms), 5)

    def test_architecture_filtered_strategy(self):
        discovery = ModelDiscovery(strategy=DiscoveryStrategy.ARCHITECTURE_FILTERED)
        terms = discovery._build_search_terms()
        # Architecture filtered should search specific architectures
        self.assertGreater(len(terms), 0)

    def test_quantization_filtered_strategy(self):
        discovery = ModelDiscovery(strategy=DiscoveryStrategy.QUANTIZATION_FILTERED)
        terms = discovery._build_search_terms()
        # Quantization filtered should search by quantization format
        self.assertGreater(len(terms), 0)

    def test_hybrid_strategy(self):
        discovery = ModelDiscovery(strategy=DiscoveryStrategy.HYBRID)
        terms = discovery._build_search_terms()
        # Hybrid should combine architecture and quantization searches
        self.assertGreater(len(terms), 0)


class TestModelRegistry(unittest.TestCase):
    """Test ModelRegistry class."""

    def setUp(self):
        self.registry = ModelRegistry()

    def test_add_model(self):
        entry = RegistryEntry(
            model_id="meta-llama/Llama-2-7b-hf",
            architecture="llama",
            quantization="Q4_K_M",
            size_gb=4.0,
            status="compatible",
            xmx_optimized=True,
        )
        self.registry.add_model(entry)
        self.assertEqual(len(self.registry._models), 1)

    def test_get_model(self):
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

    def test_get_model_not_found(self):
        result = self.registry.get_model("nonexistent/model")
        self.assertIsNone(result)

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
        self.assertEqual(llama_models[0].model_id, "meta-llama/Llama-2-7b-hf")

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


class TestCompatibilityCheck(unittest.TestCase):
    """Test end-to-end compatibility checking."""

    def setUp(self):
        self.mapper = ArchitectureMapper()
        self.quant_detector = QuantizationDetector()
        self.registry = ModelRegistry()

    def test_check_llama_q4_compatible(self):
        """LLaMA with Q4_K_M should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["LlamaForCausalLM"]})
        self.assertEqual(arch, "llama")
        self.assertTrue(self.mapper.is_supported_architecture(arch))
        quantizations = self.mapper.get_supported_quantizations(arch)
        self.assertIn("Q4_K_M", quantizations)

    def test_check_mistral_q8_compatible(self):
        """Mistral with Q8_0 should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["MistralForCausalLM"]})
        self.assertEqual(arch, "mistral")
        self.assertTrue(self.mapper.is_supported_architecture(arch))
        quantizations = self.mapper.get_supported_quantizations(arch)
        self.assertIn("Q8_0", quantizations)

    def test_check_unknown_architecture_incompatible(self):
        """Unknown architecture should be incompatible."""
        arch = self.mapper.detect_architecture({"architectures": ["UnknownModelForCausalLM"]})
        self.assertIsNone(arch)
        self.assertFalse(self.mapper.is_supported_architecture(arch))

    def test_check_incompatible_quantization(self):
        """Some architectures may not support all quantizations."""
        arch = self.mapper.detect_architecture({"architectures": ["FalconForCausalLM"]})
        self.assertEqual(arch, "falcon")
        # Falcon should support standard quantizations
        quantizations = self.mapper.get_supported_quantizations(arch)
        self.assertIn("Q4_0", quantizations)
        self.assertIn("Q8_0", quantizations)

    def test_check_moe_architecture(self):
        """Mixtral (MoE) should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["MixtralForCausalLM"]})
        self.assertEqual(arch, "mixtral")
        self.assertTrue(self.mapper.is_supported_architecture(arch))
        self.assertTrue(self.mapper.is_moe_architecture(arch))

    def test_check_gemma_architecture(self):
        """Gemma should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["GemmaForCausalLM"]})
        self.assertEqual(arch, "gemma")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_qwen_architecture(self):
        """Qwen should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["QwenForCausalLM"]})
        self.assertEqual(arch, "qwen")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_phi_architecture(self):
        """Phi should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["PhiForCausalLM"]})
        self.assertEqual(arch, "phi")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_deepseek_architecture(self):
        """DeepSeek should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["DeepseekForCausalLM"]})
        self.assertEqual(arch, "deepseek")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_yi_architecture(self):
        """Yi should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["YiForCausalLM"]})
        self.assertEqual(arch, "yi")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_zephyr_architecture(self):
        """Zephyr should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["ZephyrForCausalLM"]})
        self.assertEqual(arch, "zephyr")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_tinyllama_architecture(self):
        """TinyLlama should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["TinyLlamaForCausalLM"]})
        self.assertEqual(arch, "tinyllama")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_olmo_architecture(self):
        """OLMo should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["OLMoForCausalLM"]})
        self.assertEqual(arch, "olmo")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_internlm_architecture(self):
        """InternLM should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["InternLMForCausalLM"]})
        self.assertEqual(arch, "internlm")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_baichuan_architecture(self):
        """Baichuan should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["BaichuanForCausalLM"]})
        self.assertEqual(arch, "baichuan")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_xverse_architecture(self):
        """XVERSE should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["XverseForCausalLM"]})
        self.assertEqual(arch, "xverse")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_command_r_architecture(self):
        """Command-R should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["CommandRForCausalLM"]})
        self.assertEqual(arch, "command-r")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_codellama_architecture(self):
        """CodeLlama should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["CodeLlamaForCausalLM"]})
        self.assertEqual(arch, "codellama")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_stablelm_architecture(self):
        """StableLM should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["StableLmForCausalLM"]})
        self.assertEqual(arch, "stablelm")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_dolly_architecture(self):
        """Dolly should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["DollyForCausalLM"]})
        self.assertEqual(arch, "dolly")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_pythia_architecture(self):
        """Pythia should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["PythiaForCausalLM"]})
        self.assertEqual(arch, "pythia")
        self.assertTrue(self.mapper.is_supported_architecture(arch))

    def test_check_bloom_architecture(self):
        """BLOOM should be compatible."""
        arch = self.mapper.detect_architecture({"architectures": ["BloomForCausalLM"]})
        self.assertEqual(arch, "bloom")
        self.assertTrue(self.mapper.is_supported_architecture(arch))


class TestQuantizationDetection(unittest.TestCase):
    """Test quantization format detection."""

    def setUp(self):
        self.detector = QuantizationDetector()

    def test_detect_q4_k_m(self):
        tags = ["gguf", "q4_k_m", "quantized"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q4_K_M")

    def test_detect_q8_0(self):
        tags = ["gguf", "q8_0"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q8_0")

    def test_detect_fp16(self):
        tags = ["gguf", "fp16"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "FP16")

    def test_detect_bf16(self):
        tags = ["gguf", "bf16"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "BF16")

    def test_detect_fp32(self):
        tags = ["gguf", "fp32"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "FP32")

    def test_detect_q2_k(self):
        tags = ["gguf", "q2_k"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q2_K")

    def test_detect_q3_k(self):
        tags = ["gguf", "q3_k"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q3_K")

    def test_detect_q4_0(self):
        tags = ["gguf", "q4_0"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q4_0")

    def test_detect_q4_1(self):
        tags = ["gguf", "q4_1"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q4_1")

    def test_detect_q5_0(self):
        tags = ["gguf", "q5_0"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q5_0")

    def test_detect_q5_1(self):
        tags = ["gguf", "q5_1"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q5_1")

    def test_detect_q6_k(self):
        tags = ["gguf", "q6_k"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "Q6_K")

    def test_detect_iq4_nl(self):
        tags = ["gguf", "iq4_nl"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "IQ4_NL")

    def test_detect_iq4_xs(self):
        tags = ["gguf", "iq4_xs"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "IQ4_XS")

    def test_detect_fp8_e4m3(self):
        tags = ["gguf", "fp8_e4m3"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "FP8_E4M3")

    def test_detect_fp8_e5m2(self):
        tags = ["gguf", "fp8_e5m2"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "FP8_E5M2")

    def test_detect_fp4_e2m1(self):
        tags = ["gguf", "fp4_e2m1"]
        q = self.detector.detect_quantization(tags)
        self.assertEqual(q, "FP4_E2M1")

    def test_detect_no_quantization(self):
        tags = ["text-generation"]
        q = self.detector.detect_quantization(tags)
        self.assertIsNone(q)

    def test_detect_from_model_id(self):
        q = self.detector.detect_quantization_from_model_id(
            "TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf"
        )
        self.assertEqual(q, "Q4_K_M")

        q = self.detector.detect_quantization_from_model_id(
            "TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q8_0.gguf"
        )
        self.assertEqual(q, "Q8_0")


class TestXPUDetector(unittest.TestCase):
    """Test XPU hardware detection."""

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


class TestKernelSelector(unittest.TestCase):
    """Test SYCL kernel selection."""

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
        self.assertIn("xmx", kernel["name"].lower())

    def test_select_kernel_mistral_q8(self):
        config = KernelConfig(
            architecture="mistral",
            quantization="Q8_0",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)
        self.assertIn("xmx", kernel["name"].lower())

    def test_select_kernel_falcon_fp16(self):
        config = KernelConfig(
            architecture="falcon",
            quantization="FP16",
            xmx_cores=128,
        )
        kernel = self.selector.select_kernel(config)
        self.assertIsNotNone(kernel)


if __name__ == "__main__":
    unittest.main()
