from typing import Any, Optional, Union, Type

KNOWN_PROVIDERS: set[str] = {
    "ollama",
    "openai",
    "gemini",
    "huggingface",
    "openagi",
    "deepseek",
}

PROVIDER_ALIASES: dict[str, str] = {
    "hf": "huggingface",
    "hf-local": "huggingface",
    "hf_inference": "huggingface",
    "open-agi": "openagi",
}

_PROVIDER_REGISTRY: dict[str, Type["InferenceServer"]] = {}


def normalize_provider_name(provider: str) -> str:
    normalized = provider.strip().lower()
    return PROVIDER_ALIASES.get(normalized, normalized)


def register_provider(provider: str, server_cls: Type["InferenceServer"]) -> None:
    normalized = normalize_provider_name(provider)
    _PROVIDER_REGISTRY[normalized] = server_cls


def get_provider(provider: str) -> Type["InferenceServer"]:
    normalized = normalize_provider_name(provider)
    if normalized not in _PROVIDER_REGISTRY:
        if normalized in KNOWN_PROVIDERS:
            raise NotImplementedError(
                f"Provider '{normalized}' is recognized but not implemented yet."
            )
        raise ValueError(
            f"Unsupported provider '{normalized}'. Known providers: {sorted(KNOWN_PROVIDERS)}"
        )
    return _PROVIDER_REGISTRY[normalized]


def list_registered_providers() -> list[str]:
    return sorted(_PROVIDER_REGISTRY.keys())

class InferenceServer:
    def __init__(self, model_name: str, **kwargs_server: Optional[dict]):
        self.model_name = model_name
        
    def generate_response(self, prompt: Union[str, list[dict]], **kwargs_generation: Any) -> str:
        if type(prompt) is str:
            return self._completion(prompt, **kwargs_generation)
        elif type(prompt) is list:
            return self._chat_completion(prompt, **kwargs_generation)
        else:
            raise ValueError("Prompt must be either a string or a list of message dictionaries.")
    
    # abstract method _completion for implement in subclasses
    def _completion(self, prompt: str, **kwargs_generation: Any) -> Any:
        raise NotImplementedError("Subclasses must implement this method.")
    
    # def abstract method _chat_completion for implement in subclasses
    def _chat_completion(self, messages: list[dict], **kwargs_generation: Any) -> Any:
        raise NotImplementedError("Subclasses must implement this method.")
    