from dataclasses import dataclass
from typing import Any, Dict, List, Optional

"""
Shared utilities for the Distool distillation framework.

Provides centralized logic for chat template handling, ensuring DRY
principles across Generator (Teacher) and Trainer (Student) components.
"""

@dataclass
class ChatTemplateConfig:
    """
    Wrapped configuration for chat template handling (DRY principle).
    
    Groups all chat-related parameters into a single object to reduce
    argument counts and improve code clarity.
    
    Attributes:
        model_name: HuggingFace model ID for tokenizer loading.
        input_column: Column name for input/prompt text.
        output_column: Column name for output/response text.
        system_prompt: Optional system message to include.
        chat_format: Fallback format if tokenizer lacks template ("chatml", "alpaca").
    """
    model_name: str
    input_column: str = "prompt"
    output_column: str = "response"
    system_prompt: Optional[str] = None
    chat_format: str = "chatml"


class ChatTemplateHandler:
    """
    Centralized handler for chat template application.
    
    Manages tokenizer loading and template rendering for both
    Teacher (generation) and Student (training) phases.
    
    Usage:
        handler = ChatTemplateHandler(config)
        
        # For generation (Teacher) - no assistant response
        prompt = handler.format_for_generation(row)
        
        # For training (Student) - includes assistant response
        text = handler.format_for_training(row)
        
        # Or use as callable for Generator's prompt_template
        generator.config.prompt_template = handler
    """
    
    def __init__(self, config: ChatTemplateConfig):
        """
        Initialize the handler with configuration.
        
        Args:
            config: ChatTemplateConfig with model name and column mappings.
        """
        self.config = config
        self._tokenizer = None
    
    @property
    def tokenizer(self):
        """Lazy-load the tokenizer."""
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.config.model_name,
                    trust_remote_code=True
                )
            except ImportError:
                raise ImportError("transformers is required. Install with: pip install transformers")
        return self._tokenizer
    
    @property
    def has_chat_template(self) -> bool:
        """Check if the tokenizer has a chat template."""
        tok = self.tokenizer
        return hasattr(tok, 'apply_chat_template') and tok.chat_template is not None
    
    def _build_messages(self, row: Dict[str, Any], include_response: bool = False) -> List[Dict[str, str]]:
        """
        Build the messages list from a dataset row.
        
        Args:
            row: Dataset row containing input and optionally output columns.
            include_response: If True, includes the assistant response (for training).
            
        Returns:
            List of message dictionaries with role and content.
        """
        messages = []
        
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        
        messages.append({"role": "user", "content": row.get(self.config.input_column, "")})
        
        if include_response:
            messages.append({"role": "assistant", "content": row.get(self.config.output_column, "")})
        
        return messages
    
    def _fallback_format(self, messages: List[Dict[str, str]]) -> str:
        """
        Fallback formatting when tokenizer lacks a chat template.
        
        Args:
            messages: List of message dictionaries.
            
        Returns:
            Formatted string using the configured chat format.
        """
        if self.config.chat_format == "alpaca":
            parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                if role == "system":
                    parts.append(f"### Instruction:\n{content}")
                elif role == "user":
                    parts.append(f"### Input:\n{content}")
                elif role == "assistant":
                    parts.append(f"### Response:\n{content}")
            return "\n\n".join(parts)
        else:
            # Default: ChatML format
            parts = []
            for msg in messages:
                parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
            return "\n".join(parts)
    
    def format_for_generation(self, row: Dict[str, Any]) -> str:
        """
        Format a row for generation (Teacher).
        
        Creates a prompt with only the user message, ready for the model
        to generate a response.
        
        Args:
            row: Dataset row containing the input column.
            
        Returns:
            Formatted prompt string.
        """
        messages = self._build_messages(row, include_response=False)
        
        if self.has_chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        return self._fallback_format(messages)
    
    def format_for_training(self, row: Dict[str, Any]) -> str:
        """
        Format a row for training (Student).
        
        Creates a complete conversation including the assistant response,
        ready for SFT training.
        
        Args:
            row: Dataset row containing input and output columns.
            
        Returns:
            Formatted training text string.
        """
        messages = self._build_messages(row, include_response=True)
        
        if self.has_chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
        return self._fallback_format(messages)
    
    def __call__(self, row: Dict[str, Any]) -> str:
        """
        Make the handler callable for use as Generator's prompt_template.
        
        Enables: generator.config.prompt_template = handler
        
        Args:
            row: Dataset row.
            
        Returns:
            Formatted prompt for generation.
        """
        return self.format_for_generation(row)


# CLI-Style Logging with Colorama

from colorama import Fore, Style, init

# Initialize colorama for cross-platform support
init(autoreset=True)


def log_info(message: str) -> None:
    """Print an info message with [*] prefix in cyan."""
    print(f"{Fore.CYAN}[*]{Style.RESET_ALL} {message}")


def log_success(message: str) -> None:
    """Print a success message with [+] prefix in green."""
    print(f"{Fore.GREEN}[+]{Style.RESET_ALL} {message}")


def log_warning(message: str) -> None:
    """Print a warning message with [!] prefix in yellow."""
    print(f"{Fore.YELLOW}[!]{Style.RESET_ALL} {message}")


def log_error(message: str) -> None:
    """Print an error message with [-] prefix in red."""
    print(f"{Fore.RED}[-]{Style.RESET_ALL} {message}")


def log_step(step: int, message: str) -> None:
    """Print a step message with [STEP N] prefix in blue."""
    print(f"{Fore.BLUE}[STEP {step}]{Style.RESET_ALL} {message}")


def log_debug(message: str) -> None:
    """Print a debug message with [DEBUG] prefix in magenta."""
    print(f"{Fore.MAGENTA}[DEBUG]{Style.RESET_ALL} {message}")
