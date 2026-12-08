<p align="center">
  <img src="https://img.shields.io/github/license/Percep3/DisTool" alt="License">
  <img src="https://img.shields.io/github/stars/Percep3/DisTool?style=social" alt="GitHub stars">
</p>

# DisTool

**DisTool** is a Python framework for knowledge distillation from large language models (LLMs) to smaller, more efficient models. It simplifies the process of transferring knowledge from powerful teacher models to lightweight student models through synthetic data generation and supervised fine-tuning (SFT).

---

## Table of Contents

- [Features](#-features)
- [Installation](#-installation)
  - [From GitHub](#from-github)
  - [From Source](#from-source)
  - [Development Installation](#development-installation)
- [Quick Start](#-quick-start)
- [Usage Guide](#-usage-guide)
  - [Basic Usage](#basic-usage)
  - [Using Model Objects](#using-model-objects)
  - [Custom Configuration](#custom-configuration)
  - [Supported Model Providers](#supported-model-providers)
- [Configuration Reference](#-configuration-reference)
  - [DistillationSetup](#distillationsetup)
  - [Model Types](#model-types)
- [Examples](#-examples)
  - [Example 1: Basic Distillation](#example-1-basic-distillation)
  - [Example 2: Custom Training Parameters](#example-2-custom-training-parameters)
  - [Example 3: Using Ollama with Remote Server](#example-3-using-ollama-with-remote-server)
  - [Example 4: Reusing Generated Data](#example-4-reusing-generated-data)
- [Architecture](#️-architecture)
- [Contributing](#-contributing)
- [License](#-license)

---

## Features

- **Teacher-Student Distillation**: Transfer knowledge from large teacher models to smaller student models
- **Multiple Backend Support**: Works with Ollama, third-party APIs (OpenAI, Gemini, etc.), and local HuggingFace models
- **Flexible Configuration**: Customizable training parameters, generation settings, and dataset formats
- **Simple API**: Easy-to-use interface for quick distillation workflows
- **LoRA Support**: Efficient fine-tuning with Low-Rank Adaptation
- **Automatic Chat Templates**: Seamless handling of model-specific chat formats
- **Dataset Reuse**: Option to skip generation phase when using pre-generated data

---

## Installation

### From GitHub

DisTool is not published on PyPI yet (`pip install distool` installs an unrelated package).
Install it directly from GitHub:

```bash
pip install git+https://github.com/Percep3/DisTool.git
```

### From Source

```bash
git clone https://github.com/Percep3/DisTool.git
cd Distool
pip install -e .
```

### Development Installation

```bash
git clone https://github.com/Percep3/DisTool.git
cd Distool
pip install -e ".[dev]"
```

---

## Quick Start

```python
import datasets
from Distool.distill import DisTool, Model

# 1. Load your dataset
ds = datasets.load_dataset("your-dataset", split="train")

# 2. Define teacher and student models
teacher = Model("ollama/llama3:70b")
student = Model("google/gemma-3-1b-it")

# 3. Create DisTool and distill!
tool = DisTool(
    teacher=teacher,
    student=student,
    dataset=ds
)

output_path = tool.distill()
print(f"Model saved to: {output_path}")
```

---

## Usage Guide

### Basic Usage

The simplest way to use DisTool is with the `Model` factory class, which automatically detects the model type:

```python
from Distool.distill import DisTool, Model

# Model() auto-detects the provider from the name prefix
teacher = Model("ollama/llama3:70b")      # → OllamaModel
student = Model("google/gemma-3-1b-it")   # → LocalModel

tool = DisTool(teacher, student, dataset)
tool.distill()
```

### Using Model Objects

For more control, use explicit model classes:

```python
from Distool.distill import DisTool, DistillationSetup
from Distool.llm.models import OllamaModel, LocalModel

# Configure teacher model with custom host
teacher = OllamaModel(
    name="llama3:70b",
    host="http://your-server:11434"
)

# Configure student model with quantization
student = LocalModel(
    name="google/gemma-3-1b-it",
    device="cuda",
    quantization=4,  # 4-bit quantization
    use_lora=True,
    lora_rank=16
)

tool = DisTool(
    teacher=teacher,
    student=student,
    dataset=my_dataset,
    setup=DistillationSetup(
        output_dir="./my_distilled_model",
        num_epochs=5,
        batch_size=4
    )
)

tool.distill()
```

### Custom Configuration

Use `DistillationSetup` to customize the distillation process:

```python
from Distool.distill import DisTool, DistillationSetup, Model

setup = DistillationSetup(
    # Column mapping
    prompt_column="instruction",
    output_column="response",
    system_prompt="You are a helpful assistant.",
    
    # Training parameters
    output_dir="./distilled_model",
    num_epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    max_seq_length=2048,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    
    # Generation parameters
    temperature=0.7,
    top_p=0.9,
    max_tokens=512,
    
    # Options
    apply_chat_template=True,
    reuse_generated_dataset=False,
)

tool = DisTool(
    teacher=Model("ollama/llama3:70b"),
    student=Model("google/gemma-3-1b-it"),
    dataset=my_dataset,
    setup=setup
)

tool.distill()
```

### Supported Model Providers

| Provider | Prefix | Example | Use Case |
|----------|--------|---------|----------|
| **Ollama** | `ollama/` | `ollama/llama3:70b` | Local inference server |
| **HuggingFace** | None or `hf/` | `google/gemma-3-1b-it` | Local models (student) |
| **OpenAI** | `openai/` | `openai/gpt-4` | API-based teacher |
| **Gemini** | `gemini/` | `gemini/gemini-pro` | API-based teacher |
| **Anthropic** | `anthropic/` | `anthropic/claude-3` | API-based teacher |
| **DeepSeek** | `deepseek/` | `deepseek/deepseek-chat` | API-based teacher |

> ⚠️ **Note**: Student models must be local HuggingFace models since SFT requires access to model weights.

---

## Configuration Reference
### DistillationSetup

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt_column` | `str` | `"prompt"` | Dataset column containing input prompts |
| `output_column` | `str` | `"response"` | Dataset column for generated/expected outputs |
| `system_prompt` | `str` | `None` | System prompt prepended to each request |
| `output_dir` | `str` | `"./distilled_model"` | Directory to save the trained model |
| `num_epochs` | `int` | `3` | Number of training epochs |
| `batch_size` | `int` | `4` | Batch size per device |
| `learning_rate` | `float` | `2e-4` | Learning rate for training |
| `max_seq_length` | `int` | `2048` | Maximum sequence length |
| `gradient_accumulation_steps` | `int` | `1` | Gradient accumulation steps |
| `gradient_checkpointing` | `bool` | `True` | Enable gradient checkpointing |
| `temperature` | `float` | `0.7` | Sampling temperature for generation |
| `top_p` | `float` | `0.9` | Nucleus sampling probability |
| `max_tokens` | `int` | `512` | Maximum tokens to generate |
| `apply_chat_template` | `bool` | `True` | Apply model's chat template |
| `reuse_generated_dataset` | `bool` | `False` | Skip generation if output column exists |
| `mode` | `str` | `"black"` | Distillation mode (`"black"` or `"white"`) |

### Model Types

#### OllamaModel

```python
OllamaModel(
    name="llama3:70b",
    host="http://localhost:11434",
    follow_redirects=True,
    generation_kwargs={}
)
```

#### LocalModel

```python
LocalModel(
    name="google/gemma-3-1b-it",
    device="auto",           # "cuda", "cpu", or "auto"
    quantization=None,       # 4, 8, or None
    torch_dtype="auto",
    trust_remote_code=False,
    use_lora=True,
    lora_rank=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"]
)
```

#### ThirdModel

```python
ThirdModel(
    name="openai/gpt-4",
    api_key="sk-...",        # Or use environment variable
    base_url=None,
    generation_kwargs={}
)
```

---

## Examples

### Example 1: Basic Distillation

```python
import datasets
from Distool.distill import DisTool, Model

# Load a dataset with prompts
ds = datasets.load_dataset("databricks/dolly-15k", split="train[:1000]")

# Simple distillation
tool = DisTool(
    teacher=Model("ollama/llama3:70b"),
    student=Model("google/gemma-3-1b-it"),
    dataset=ds
)

tool.distill()
```

### Example 2: Custom Training Parameters

```python
import datasets
from Distool.distill import DisTool, DistillationSetup, Model

ds = datasets.load_dataset("your-dataset", split="train")

tool = DisTool(
    teacher=Model("ollama/llama3:70b"),
    student=Model("google/gemma-3-1b-it", device="cuda", quantization=4),
    dataset=ds,
    setup=DistillationSetup(
        prompt_column="input",
        output_column="output",
        output_dir="./custom_model",
        num_epochs=5,
        batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        max_seq_length=1024,
    )
)

tool.distill()
```

### Example 3: Using Ollama with Remote Server

```python
from Distool.distill import DisTool, Model
from Distool.llm.models import OllamaModel

# Connect to remote Ollama server
teacher = OllamaModel(
    name="llama3:70b",
    host="http://192.168.1.100:11434"
)

student = Model("google/gemma-3-1b-it")

tool = DisTool(teacher, student, dataset)
tool.distill()
```

### Example 4: Reusing Generated Data

```python
from Distool.distill import DisTool, DistillationSetup, Model

# If your dataset already has teacher responses, skip generation
tool = DisTool(
    teacher=Model("ollama/llama3:70b"),
    student=Model("google/gemma-3-1b-it"),
    dataset=dataset_with_responses,
    setup=DistillationSetup(
        prompt_column="input",
        output_column="output",          # This column already exists
        reuse_generated_dataset=True,    # Skip generation phase
    )
)

tool.distill()
```

---

## Architecture

```
DisTool/
├── distill/
│   ├── distool.py      # Main DisTool orchestrator
│   ├── configs.py      # Configuration dataclasses
│   ├── generator.py    # Synthetic data generation
│   ├── trainer.py      # SFT training wrapper
│   └── utils.py        # Chat template utilities
└── llm/
    ├── models.py       # Model abstractions (OllamaModel, LocalModel, etc.)
    ├── backend.py      # Inference backend interface
    └── servers/
        └── ollama.py   # Ollama server implementation
```

**Workflow**:
1. **Generation Phase**: Teacher model generates responses for input prompts
2. **Training Phase**: Student model is fine-tuned on generated data using SFT

---

## Contributing

We welcome contributions! Here's how you can help:

### Getting Started

1. **Fork the repository**
   ```bash
   git clone https://github.com/Percep3/DisTool.git
   cd Distool
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install development dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

### Development Guidelines

- **Code Style**: We use `black` for formatting and `isort` for import sorting
  ```bash
  black .
  isort .
  ```

- **Linting**: Run `flake8` to check for issues
  ```bash
  flake8 Distool/
  ```

- **Testing**: Run tests with `pytest`
  ```bash
  pytest tests/
  ```

### Pull Request Process

1. Ensure your code follows the style guidelines
2. Add tests for new functionality
3. Update documentation as needed
4. Submit a pull request with a clear description

### Reporting Issues

- Use the [GitHub Issues](https://github.com/Percep3/DisTool/issues) page
- Include a minimal reproducible example
- Specify your Python version and dependencies

### Feature Requests

We're open to new ideas! Please open an issue with:
- Clear description of the feature
- Use case and motivation
- Possible implementation approach (optional)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/Percep3">Percep3</a>
</p>
