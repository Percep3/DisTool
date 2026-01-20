"""
Unified Model abstraction for DisTool.

This module provides a clean, user-facing API for specifying models:
- OllamaModel: For Ollama server connections
- ThirdModel: For third-party APIs (OpenAI, Gemini, DeepSeek, etc.)
- LocalModel: For local HuggingFace Transformers models
- Model: Factory class that auto-detects the right type from a model string
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

from .backboneService import InferenceServer, normalize_provider_name


# =============================================================================
# Provider Detection
# =============================================================================

THIRD_PARTY_PROVIDERS: frozenset[str] = frozenset({
    "openai", "gemini", "anthropic", "claude", "deepseek",
    "openagi", "cohere", "mistral-api", "groq", "together"
})

OLLAMA_PROVIDERS: frozenset[str] = frozenset({"ollama"})

LOCAL_PROVIDERS: frozenset[str] = frozenset({
    "huggingface", "hf", "hf-local", "local", "transformers"
})


def detect_provider_type(model_name: str) -> Literal["ollama", "third", "local"]:
    """
    Detect the provider type from a model name string.
    
    Args:
        model_name: Full model identifier (e.g., "ollama/llama3", "openai/gpt-4")
    
    Returns:
        One of "ollama", "third", or "local"
    """
    if "/" not in model_name:
        # No provider prefix - assume local HuggingFace model
        return "local"
    
    provider = model_name.split("/")[0].lower().strip()
    provider = normalize_provider_name(provider)
    
    if provider in OLLAMA_PROVIDERS:
        return "ollama"
    elif provider in THIRD_PARTY_PROVIDERS:
        return "third"
    elif provider in LOCAL_PROVIDERS:
        return "local"
    else:
        # Unknown provider with slash - assume HuggingFace org/model format
        return "local"


# =============================================================================
# Base Model Class
# =============================================================================

@dataclass
class BaseModel(ABC):
    """
    Abstract base class for all model types.
    
    All model types must implement:
    - get_server(): Returns an InferenceServer for generation
    - model_id: The clean model identifier (without provider prefix)
    """
    
    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return the clean model identifier."""
        pass
    
    @property
    @abstractmethod
    def provider_type(self) -> str:
        """Return the provider type (ollama, third, local)."""
        pass
    
    @abstractmethod
    def get_server(self) -> InferenceServer:
        """Return an InferenceServer instance for this model."""
        pass
    
    def is_local(self) -> bool:
        """Check if this model can be used for local SFT training."""
        return False


# =============================================================================
# OllamaModel
# =============================================================================

@dataclass
class OllamaModel(BaseModel):
    """
    Model configuration for Ollama server connections.
    
    Args:
        name: Model name (e.g., "llama3:70b" or "ollama/llama3:70b")
        host: Ollama server URL
        follow_redirects: Whether to follow HTTP redirects
        generation_kwargs: Default generation parameters (temperature, top_p, etc.)
    
    Example:
        >>> model = OllamaModel("llama3:70b", host="http://localhost:11434")
        >>> model = OllamaModel("ollama/llama3:70b")  # Also works
    """
    name: str
    host: str = "http://localhost:11434"
    follow_redirects: bool = True
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        # Strip provider prefix if present
        if self.name.lower().startswith("ollama/"):
            self.name = self.name.split("/", 1)[1]
    
    @property
    def model_id(self) -> str:
        return self.name
    
    @property
    def provider_type(self) -> str:
        return "ollama"
    
    def get_server(self) -> InferenceServer:
        from .servers.ollama import OllamaServer
        return OllamaServer(
            model_name=self.name,
            host=self.host,
            follow_redirects=self.follow_redirects,
        )


# =============================================================================
# ThirdModel (OpenAI, Gemini, DeepSeek, etc.)
# =============================================================================

@dataclass
class ThirdModel(BaseModel):
    """
    Model configuration for third-party API providers.
    
    Supports: OpenAI, Gemini, Anthropic, DeepSeek, Cohere, Mistral, Groq, Together
    
    Args:
        name: Full model name with provider (e.g., "openai/gpt-4", "gemini/gemini-pro")
        api_key: API key for the provider (or use environment variable)
        base_url: Custom base URL (for proxies or compatible APIs)
        generation_kwargs: Default generation parameters
    
    Example:
        >>> model = ThirdModel("openai/gpt-4", api_key="sk-...")
        >>> model = ThirdModel("gemini/gemini-pro")  # Uses GEMINI_API_KEY env var
    """
    name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    
    _provider: str = field(init=False, repr=False)
    _model_name: str = field(init=False, repr=False)
    
    def __post_init__(self):
        if "/" not in self.name:
            raise ValueError(
                f"ThirdModel requires 'provider/model' format, got: '{self.name}'"
            )
        self._provider, self._model_name = self.name.split("/", 1)
        self._provider = normalize_provider_name(self._provider)
    
    @property
    def model_id(self) -> str:
        return self._model_name
    
    @property
    def provider(self) -> str:
        return self._provider
    
    @property
    def provider_type(self) -> str:
        return "third"
    
    def get_server(self) -> InferenceServer:
        # TODO: Implement specific servers for each provider
        raise NotImplementedError(
            f"Third-party provider '{self._provider}' is not yet implemented. "
            f"Supported providers coming soon: {sorted(THIRD_PARTY_PROVIDERS)}"
        )


# =============================================================================
# LocalModel (HuggingFace Transformers)
# =============================================================================

@dataclass
class LocalModel(BaseModel):
    """
    Model configuration for local HuggingFace Transformers models.
    
    Can be used as both Teacher (inference) and Student (training).
    
    Args:
        name: HuggingFace model ID or local path (e.g., "meta-llama/Llama-2-7b-hf")
        device: Device to run on ("cuda", "cpu", "auto")
        quantization: Bits for quantization (4, 8, or None)
        torch_dtype: Data type ("float16", "bfloat16", "float32", "auto")
        trust_remote_code: Whether to trust remote code in the model
        generation_kwargs: Default generation parameters
    
    Example:
        >>> model = LocalModel("google/gemma-2b")
        >>> model = LocalModel("meta-llama/Llama-2-7b-hf", device="cuda", quantization=4)
    """
    name: str
    device: str = "auto"
    quantization: Optional[int] = None
    torch_dtype: str = "auto"
    trust_remote_code: bool = False
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    
    # LoRA configuration (for training as student)
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    
    def __post_init__(self):
        # Strip local provider prefixes if present
        for prefix in ("huggingface/", "hf/", "local/", "transformers/"):
            if self.name.lower().startswith(prefix):
                self.name = self.name[len(prefix):]
                break
    
    @property
    def model_id(self) -> str:
        return self.name
    
    @property
    def provider_type(self) -> str:
        return "local"
    
    def is_local(self) -> bool:
        return True
    
    def get_server(self) -> InferenceServer:
        # TODO: Implement local Transformers inference server
        raise NotImplementedError(
            "Local Transformers inference server not yet implemented. "
            "Use LocalModel for student training, or use OllamaModel for teacher inference."
        )
    
    def to_student_config(self):
        """Convert to StudentConfig for backward compatibility."""
        from Distool.distill.configs import StudentConfig
        return StudentConfig(
            model_name=self.name,
            quantization=self.quantization,
            use_lora=self.use_lora,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
        )


# =============================================================================
# Model Factory (Auto-detection)
# =============================================================================

class Model:
    """
    Factory class that creates the appropriate model type from a string.
    
    Automatically detects whether the model is Ollama, third-party API, or local
    based on the model name prefix.
    
    Args:
        name: Model identifier (e.g., "ollama/llama3", "openai/gpt-4", "meta-llama/Llama-2-7b")
        **kwargs: Provider-specific arguments (host, api_key, device, etc.)
    
    Example:
        >>> teacher = Model("ollama/llama3:70b", host="http://localhost:11434")
        >>> student = Model("google/gemma-2b", device="cuda")
        
        # Equivalent to:
        >>> teacher = OllamaModel("llama3:70b", host="http://localhost:11434")
        >>> student = LocalModel("google/gemma-2b", device="cuda")
    """
    
    def __new__(cls, name: str, **kwargs) -> Union[OllamaModel, ThirdModel, LocalModel]:
        provider_type = detect_provider_type(name)
        
        if provider_type == "ollama":
            # Filter kwargs relevant to OllamaModel
            ollama_kwargs = {
                k: v for k, v in kwargs.items()
                if k in ("host", "follow_redirects", "generation_kwargs")
            }
            return OllamaModel(name=name, **ollama_kwargs)
        
        elif provider_type == "third":
            # Filter kwargs relevant to ThirdModel
            third_kwargs = {
                k: v for k, v in kwargs.items()
                if k in ("api_key", "base_url", "generation_kwargs")
            }
            return ThirdModel(name=name, **third_kwargs)
        
        else:  # local
            # Filter kwargs relevant to LocalModel
            local_kwargs = {
                k: v for k, v in kwargs.items()
                if k in ("device", "quantization", "torch_dtype", "trust_remote_code",
                         "generation_kwargs", "use_lora", "lora_rank", "lora_alpha", 
                         "target_modules")
            }
            return LocalModel(name=name, **local_kwargs)


# =============================================================================
# Type alias for convenience
# =============================================================================

ModelType = Union[str, BaseModel, OllamaModel, ThirdModel, LocalModel]
