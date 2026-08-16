# Contributing Guide

This document provides guidelines for contributing to the vLLM XPU GGUF Plugin project.

**See [ROADMAP.md](../ROADMAP.md) for how contributions fit into the 8-phase development lifecycle.**

## Development Workflow

### 1. Fork & Clone

```bash
git clone https://github.com/your-username/vllm-xpu-gguf-plugin.git
cd vllm-xpu-gguf-plugin
git remote add upstream https://github.com/original-org/vllm-xpu-gguf-plugin.git
```

### 2. Create Development Branch

```bash
git checkout -b feature/your-feature-name
```

### 3. Set Up Development Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install development dependencies
pip install -e ".[dev,test]"

# Set up pre-commit hooks
pre-commit install
```

### 4. Make Changes

Follow the coding standards and write tests for your changes.

### 5. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=xpu_gguf_plugin --cov-report=html

# Run specific test category
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/kernel/ -v
```

### 6. Submit Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub with:
- Clear description of changes
- Test results
- Performance benchmarks (if applicable)
- Screenshots/logs for visual changes

## Coding Standards

### Python Code Style

- Follow [PEP 8](https://peps.python.org/pep-0008/)
- Use [Black](https://black.readthedocs.io/) for formatting (line length: 88)
- Use [isort](https://pycqa.github.io/isort/) for import sorting
- Use [mypy](http://mypy-lang.org/) for type checking
- Use [ruff](https://docs.astral.sh/ruff/) for linting

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Type check
mypy src/

# Lint
ruff check src/ tests/
```

### C++ Code Style

- Follow [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
- Use [clang-format](https://clang.llvm.org/docs/ClangFormat.html) for formatting
- Use [clang-tidy](https://clang.llvm.org/extra/clang-tidy/) for linting

```bash
# Format C++ code
clang-format -i src/csrc/**/*.cpp src/csrc/**/*.h

# Lint C++ code
clang-tidy src/csrc/**/*.cpp -- --std=c++17
```

### SYCL Code Style

- Follow Intel oneAPI SYCL best practices
- Use descriptive kernel names
- Include kernel profiling markers
- Document XMX optimization choices

```cpp
// Good SYCL kernel naming
__attribute__((sycl_kernel))
void dequant_q4_k_m_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    float* __restrict__ dst,
    sycl::nd_range<3> execution_range
) {
    // Kernel implementation
}

// Bad SYCL kernel naming
__attribute__((sycl_kernel))
void kernel1(
    const uint8_t* src,
    const float* scales,
    float* dst,
    sycl::nd_range<3> range
) {
    // Kernel implementation
}
```

## Commit Message Guidelines

Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, semicolons, etc.)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Adding or updating tests
- `build`: Build system changes
- `ci`: CI/CD changes
- `chore`: Other changes

### Examples

```
feat(kernels): add Q6_K dequantization kernel

Implement Q6_K dequantization kernel with three-scale support.
Optimized for XMX matrix engine on B70.

Closes #123
```

```
fix(parser): handle malformed GGUF files gracefully

Add validation for GGUF magic number and version.
Return descriptive error messages for invalid files.
```

```
perf(matmul): optimize XMX matmul for B70

Use 512-bit XMX operations on B70 for 2x throughput.
Add runtime detection for B60 vs B70 capabilities.
```

## Review Process

### Code Review Checklist

- [ ] Tests pass locally
- [ ] Code follows style guidelines
- [ ] New code has corresponding tests
- [ ] Documentation is updated
- [ ] Performance impact is measured (if applicable)
- [ ] No security vulnerabilities introduced
- [ ] Backward compatibility maintained

### Reviewer Responsibilities

- Review for correctness, performance, and maintainability
- Suggest improvements and alternatives
- Verify test coverage
- Check for potential edge cases
- Ensure documentation is updated

## Issue Reporting

### Bug Reports

Include:
- System information (OS, GPU, driver version)
- Reproduction steps
- Expected vs actual behavior
- Logs and stack traces
- Model file (if applicable)

### Feature Requests

Include:
- Use case description
- Expected behavior
- Proposed solution (if any)
- Performance requirements

## Documentation Standards

### Docstrings

Use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings):

```python
def dequant_q4_k_m(
    q_weight: torch.Tensor,
    scales: torch.Tensor
) -> torch.Tensor:
    """Dequantize Q4_K_M format weights.

    Args:
        q_weight: Quantized weight tensor (uint8, shape: [M, K/32])
        scales: Scale factors (float32, shape: [M, 10])

    Returns:
        Dequantized weight tensor (float16, shape: [M, K])

    Raises:
        ValueError: If input shapes are incompatible
        RuntimeError: If XPU device is unavailable
    """
```

### README Updates

Update README.md when:
- Adding new features
- Changing installation instructions
- Modifying configuration options
- Updating performance benchmarks

## Release Process

### Version Numbering

Follow [Semantic Versioning](https://semver.org/):

- `MAJOR`: Incompatible API changes
- `MINOR`: Backward-compatible features
- `PATCH`: Backward-compatible bug fixes

### Release Checklist

- [ ] All tests pass
- [ ] Documentation is updated
- [ ] CHANGELOG.md is updated
- [ ] Version number is bumped
- [ ] Release notes are written
- [ ] Wheel packages are built
- [ ] Release is tagged in Git

### Creating a Release

```bash
# Bump version
python scripts/bump_version.py minor

# Build wheels
python setup.py bdist_wheel

# Create release
git tag -a v1.1.0 -m "Release v1.1.0"
git push origin v1.1.0

# Publish to PyPI
twine upload dist/*
```

## Community Guidelines

### Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Provide constructive feedback
- Focus on ideas, not people
- Report inappropriate behavior

### Communication Channels

- **GitHub Issues**: Bug reports, feature requests
- **GitHub Discussions**: General questions, discussions
- **Discord/Slack**: Real-time chat (if available)

### Getting Help

- Check documentation and existing issues
- Search discussions for similar questions
- Ask in community channels
- Provide context and reproduction steps
