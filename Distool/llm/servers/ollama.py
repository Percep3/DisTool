from ..backboneService import InferenceServer
from ollama import ChatResponse, Client
from typing import Any, Optional
from Distool.distill.utils import log_debug

class OllamaServer(InferenceServer):
    def __init__(self, model_name: str, host: str = "http://localhost:11434", follow_redirects: bool = True, **kwargs_server: Optional[dict]):
        super().__init__(model_name, **kwargs_server)
        self.host = host
        self.client = Client(host=self.host, follow_redirects=follow_redirects, **kwargs_server)

    def _completion(self, prompt: str, **kwargs_generation: Any) -> Any:
        response: ChatResponse = self.client.chat(model=self.model_name, messages=[
            {
                'role': 'user',
                'content': prompt,
            },
        ])
        log_debug(response['message']['content'])
        return response.message
    
    def _chat_completion(self, messages: list[dict], **kwargs_generation: Any) -> Any:
        response: ChatResponse = self.client.chat(model=self.model_name, messages=messages)
        return response.message