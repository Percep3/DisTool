import os
from typing import Any, Optional, Union

from .backboneService import get_provider, normalize_provider_name, register_provider
from .servers.ollama import OllamaServer

register_provider("ollama", OllamaServer)


def _split_provider_model(model_name: str) -> tuple[Optional[str], str]:
    if "/" not in model_name:
        return None, model_name
    provider_part, model_part = model_name.split("/", 1)
    provider_part = normalize_provider_name(provider_part)
    if not provider_part:
        return None, model_name
    return provider_part, model_part


class BackLLM:
    def __init__(self, model_name: str, **kwargs_server: Optional[dict[Any, Any]]):
        self.model_name = model_name

        provider, stripped_model = _split_provider_model(self.model_name)
        if provider is None:
            provider = os.environ.get("DISTOOL_LLM_PROVIDER")
            if not provider:
                raise ValueError(
                    "Missing provider. Use 'provider/model' prefix or set DISTOOL_LLM_PROVIDER."
                )

        server_cls = get_provider(provider)
        self.server = server_cls(stripped_model, **kwargs_server)  # type: ignore

    def generate_response(self, message:Union[str, list[dict]], **kwargs_generation) -> Any:
        return self.server.generate_response(prompt=message, **kwargs_generation)
        