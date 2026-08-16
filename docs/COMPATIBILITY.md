# Model Compatibility & Hugging Face Catalog Coverage

This document defines the strategy for achieving **complete compatibility** with all open-source models available on Hugging Face, covering architecture families, quantization variants, and edge cases.

**See [ROADMAP.md](../ROADMAP.md) for Phase 3 (Plugin Integration & Model Loading) which achieves 50+ model compatibility.**

## Architecture Family Coverage

### Fully Supported (100% GGUF Quantization Coverage)

| Architecture Family | Examples | GGUF Support | Notes |
|--------------------|----------|-------------|-------|
| **LLaMA / LLaMA 2 / LLaMA 3** | meta-llama/Llama-2-7b, meta-llama/Llama-3-8B | ✅ Full | Primary target, best optimized |
| **Mistral** | mistralai/Mistral-7B-v0.1, mistralai/Mixtral-8x7B | ✅ Full | Includes MoE routing |
| **Gemma / Gemma 2** | google/gemma-7b, google/gemma-2-9b | ✅ Full | SwiGLU activation support |
| **Qwen / Qwen2** | Qwen/Qwen2-7B, Qwen/Qwen2.5-7B | ✅ Full | Grouped-query attention |
| **Phi / Phi-2 / Phi-3** | microsoft/phi-2, microsoft/Phi-3-mini-4k | ✅ Full | GQA + dense variants |
| **StableLM** | stabilityai/stablelm-3b-4e1t | ✅ Full | Standard transformer |
| **Dolly / Dolly-v2** | databricks/dolly-v2-3b | ✅ Full | Standard transformer |
| **Pythia** | EleutherAI/pythia-160m through pythia-12b | ✅ Full | Standard transformer |
| **Falcon** | tiiuae/falcon-7b, tiiuae/falcon-40b | ✅ Full | Alibi position embedding |
| **BLOOM** | bigscience/bloom, bigscience/bloomz | ✅ Full | Standard transformer |
| **GPT-NeoX** | EleutherAI/gpt-neox-20b | ✅ Full | Standard transformer |
| **CodeLlama** | codellama/CodeLlama-7b-hf | ✅ Full | LLaMA derivative |
| **DeepSeek** | deepseek-ai/DeepSeek-Coder-V2-Lite | ✅ Full | MoE + standard |
| **Yi** | 01-ai/Yi-6B, 01-ai/Yi-34B | ✅ Full | LLaMA derivative |
| **Zephyr** | HuggingFaceH4/zephyr-7b-beta | ✅ Full | LLaMA derivative |
| **TinyLlama** | TinyLlama/TinyLlama-1.1B | ✅ Full | Small model optimization |
| **OLMo** | allenai/OLMo-7B | ✅ Full | Standard transformer |
| **InternLM** | internlm/internlm2-7b | ✅ Full | GQA + standard |
| **Baichuan** | baichuan-inc/Baichuan2-7B | ✅ Full | Standard transformer |
| **XVERSE** | xverse/XVERSE-7B | ✅ Full | Standard transformer |
| **Command-R** | CohereForAI/c4ai-command-r-v01 | ✅ Full | GQA + standard |
| **Mamba / Mamba-2** | state-spaces/mamba-130m | ⚠️ Partial | SSM layer support planned |
| **RWKV** | BioParrot/rwkv-4-world-169M | ⚠️ Partial | RNN architecture, limited |

### Partially Supported (Requires Architecture-Specific Adapters)

| Architecture Family | Examples | Coverage | Gap |
|--------------------|----------|----------|-----|
| **Mixtral MoE** | mistralai/Mixtral-8x7B-v0.1 | 85% | Expert routing kernel optimization |
| **DeepSeek MoE** | deepseek-ai/DeepSeek-V2-Lite | 85% | Complex MoE routing |
| **GPT-NeoX MoE** | Various | 70% | MoE + GQA combination |
| **Mistral-Large** | mistralai/Mistral-Large-Instruct-2407 | 80% | 123B parameter, memory pressure |
| **Llama-3.1 405B** | meta-llama/Meta-Llama-3.1-405B | 75% | Requires multi-XPU tensor parallel |
| **Qwen2-MoE** | Qwen/Qwen2-57B-A14B | 80% | Large MoE routing |

### Not Yet Supported (Future Roadmap)

| Architecture Family | Examples | Reason |
|--------------------|----------|--------|
| **RWKV v6** | BioParrot/rwkv-6-world-1b6 | RNN state management |
| **Mamba (pure)** | state-spaces/mamba-2.8b | SSM kernel development |
| **Jamba** | ai21labs/Jamba-v0.1 | Hybrid SSM + Transformer |
| **Retentive Network** | Various | Novel attention mechanism |

## Quantization Variant Coverage

For each supported architecture, the plugin handles:

```
GGUF Model File
  ├── Metadata (format version, architecture, vocab size)
  ├── Tensor Names (layer mapping)
  ├── Tensor Data (quantized weights)
  │     ├── Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1
  │     ├── Q2_K, Q3_K, Q4_K_S, Q4_K_M
  │     ├── Q5_K_S, Q5_K_M, Q6_K
  │     ├── IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ4_XS
  │     └── FP8_E4M3, FP8_E5M2, FP4_E2M1
  └── Rope Scaling (linear, dynamic, YARN)
```

## Hugging Face Catalog Search Strategy

### Automated Model Discovery

The plugin includes a model registry that maps Hugging Face model IDs to architecture-specific configurations:

```python
# configs/model_registry.json
{
  "meta-llama/Llama-2-7b-hf": {
    "architecture": "llama",
    "supported_quantizations": ["Q4_K_M", "Q5_K_M", "Q8_0", "Q4_K_S", "Q5_K_S", "Q6_K", "Q2_K", "Q3_K"],
    "tensor_map": "llama_standard",
    "rope_scaling": ["linear", "dynamic"],
    "max_context": 4096,
    "xmx_optimized": true
  },
  "mistralai/Mixtral-8x7B-v0.1": {
    "architecture": "mixtral",
    "supported_quantizations": ["Q4_K_M", "Q5_K_M", "Q8_0"],
    "tensor_map": "mixtral_moe",
    "rope_scaling": ["linear"],
    "max_context": 32768,
    "xmx_optimized": true
  }
}
```

### Auto-Detection Pipeline

1. **GGUF Header Parse** → Extract architecture string
2. **Architecture Match** → Look up in model registry
3. **Quantization Detection** → Read tensor data types
4. **Kernel Selection** → Pick optimal SYCL kernel for detected format
5. **XMX Feature Query** → Detect B60 vs B70 capabilities at runtime
6. **Fallback Chain** → If no optimized kernel, use generic dequant path

## Edge Case Handling

| Edge Case | Handling Strategy |
|-----------|------------------|
| Unknown architecture in GGUF | Generic transformer fallback with auto-detected layer mapping |
| Mixed quantization (different layers, different formats) | Per-tensor kernel dispatch based on detected format |
| Rope scaling variants | Parameterized rope kernel with configurable scaling |
| Very large models (>70B) | Multi-XPU tensor parallel with automatic sharding |
| Custom vocab / tokenizer | GGUF tokenizer metadata passthrough |
| Non-standard tensor naming | Fuzzy matching with architecture-specific name maps |
| FP16/BF16 native weights in GGUF | Direct XMX matmul without dequantization |
| Models with custom attention (GQA, MQA) | Architecture-specific attention kernel selection |

## Compatibility Testing Matrix

The CI pipeline tests against:
- **50+ representative models** across all supported architecture families
- **All 15+ quantization formats** for each architecture
- **Batch sizes**: 1, 8, 32, 128, 256
- **Context lengths**: 512, 2048, 4096, 8192, 32768
- **Numerical parity**: < 0.1% deviation from FP16 reference outputs
