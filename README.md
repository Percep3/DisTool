# DisTool

A Python tool for knowledge distillation from large language models (LLMs) to smaller, more efficient models.

## Features

- **Teacher-Student Distillation**: Transfer knowledge from large teacher models to smaller student models
- **Multiple Backend Support**: Works with Ollama, third-party APIs, and local HuggingFace models
- **Flexible Configuration**: Customizable training parameters, generation settings, and dataset formats
- **Simple API**: Easy-to-use interface for quick distillation workflows

## Installation

```bash
pip install distool
```

Or install from source:

```bash
git clone https://github.com/Percep3/Distool.git
cd Distool
pip install -e .
```

## Quick Start

```python
from Distool.distill import DisTool

# Create a distillation tool
tool = DisTool(
    teacher="ollama/llama3:70b",      # Large teacher model
    student="google/gemma-3-1b-it",   # Smaller student model
    dataset=my_dataset                 # Your training dataset
)

# Run distillation
tool.distill()
```

## Usage with Model Objects

For more control, use explicit model objects:

```python
from Distool.distill import DisTool, DistillationSetup
from Distool.llm.models import OllamaModel, LocalModel

# Configure teacher model
teacher = OllamaModel("llama3:70b")

# Configure student model
student = LocalModel("google/gemma-3-1b-it")

# Create distillation tool with custom setup
tool = DisTool(
    teacher=teacher,
    student=student,
    dataset=my_dataset,
    setup=DistillationSetup(
        # Custom configuration options
    )
)

tool.distill()
```

## Requirements

- Python >= 3.10
- PyTorch
- Transformers
- Datasets
- TRL (Transformer Reinforcement Learning)

## License

MIT License
