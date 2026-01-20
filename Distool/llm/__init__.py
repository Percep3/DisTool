"""
LLM Backend and Model abstraction for DisTool.

This module provides:
- Model classes (OllamaModel, ThirdModel, LocalModel) for user-facing configuration
- Backend infrastructure for inference servers
"""

from .models import (
    Model,
    OllamaModel,
    ThirdModel,
    LocalModel,
    BaseModel,
    ModelType,
)

__all__ = [
    # Primary API
    "Model",
    "OllamaModel",
    "ThirdModel", 
    "LocalModel",
    
    # Types
    "BaseModel",
    "ModelType",
]
