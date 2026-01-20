from .distool import DisTool
from .configs import DistillationSetup

# Model classes (re-export from llm module for convenience)
from Distool.llm.models import (
    Model,
    OllamaModel,
    ThirdModel,
    LocalModel,
)

# Legacy imports (for backward compatibility)
from .generetor import Generator
from .configs import (
    DistillationConfig,
    GeneratorConfig,
    GenerationParams,
    StudentConfig,
    TrainingConfig,
    DatasetFormatConfig,
    ServerConfig,
    OllamaServerConfig,
)
from .utils import ChatTemplateHandler, ChatTemplateConfig

__all__ = [
    # Primary API (recommended)
    "DisTool",
    "DistillationSetup",
    "Model",
    "OllamaModel",
    "ThirdModel",
    "LocalModel",
    "DistillationConfig",
    "GeneratorConfig",
    "GenerationParams",
    "StudentConfig",
    "TrainingConfig",
    "DatasetFormatConfig",
    "ChatTemplateHandler",
    "ChatTemplateConfig",
    "ServerConfig",
    "OllamaServerConfig",
]
