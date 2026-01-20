"""
Configuration classes for the Distool distillation framework.

These dataclasses group related arguments into meaningful objects,
reducing function signature complexity and improving code clarity.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Union


@dataclass
class GeneratorConfig:
    """
    Configuration for dataset column mapping and prompt formatting.
    
    Attributes:
        prompt_column: Name of the column containing the prompt text.
        output_column: Name of the column to store generated responses.
        system_prompt: Optional system prompt to prepend to each request.
        prompt_template: Optional template string with {prompt} placeholder,
                         or a callable(row) -> str|list[dict] for custom formatting.
    """
    prompt_column: str = "prompt"
    output_column: str = "response"
    system_prompt: Optional[str] = None
    prompt_template: Optional[Union[str, Callable[[dict], Union[str, list[dict]]]]] = None


@dataclass
class GenerationParams:
    """
    Parameters for LLM generation passed to the generate() method.
    
    Attributes:
        temperature: Sampling temperature (higher = more random).
        top_p: Nucleus sampling probability threshold.
        max_tokens: Maximum number of tokens to generate.
        num_proc: Number of processes for parallel dataset mapping.
        extra: Additional provider-specific parameters.
    """
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    num_proc: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to kwargs dict for passing to LLM backend."""
        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        kwargs.update(self.extra)
        return kwargs


# API providers that cannot be used for local SFT training
API_ONLY_PROVIDERS: frozenset[str] = frozenset({
    "openai", "gemini", "anthropic", "claude", "deepseek", 
    "openagi", "cohere", "mistral-api", "groq", "together"
})


@dataclass
class StudentConfig:
    """
    Configuration for the student model initialization.
    
    The student model MUST be a locally fine-tuneable model (HuggingFace Hub ID
    or local path). API-based models (OpenAI, Gemini, etc.) cannot be used as
    students because SFT requires direct access to model weights.
    
    Attributes:
        model_name: HuggingFace model ID or local path (e.g., "meta-llama/Llama-2-7b-hf").
        quantization: Bits for quantization (4, 8, or None).
        use_lora: Whether to use LoRA adapters.
        lora_rank: LoRA rank (r) if enabled.
        lora_alpha: LoRA alpha if enabled.
        target_modules: List of target modules for LoRA.
    """
    model_name: str
    quantization: Optional[int] = None
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

    def __post_init__(self) -> None:
        """Validate that model_name is not an API-only provider."""
        self._validate_local_model()

    def _validate_local_model(self) -> None:
        """Ensure the model is locally trainable, not an API service."""
        # Check for "provider/model" format pointing to API services
        if "/" in self.model_name:
            provider = self.model_name.split("/")[0].lower().strip()
            if provider in API_ONLY_PROVIDERS:
                raise ValueError(
                    f"Student model cannot be an API provider '{provider}'. "
                    f"SFT requires local model weights. Use a HuggingFace model ID "
                    f"(e.g., 'meta-llama/Llama-2-7b-hf') or a local path instead."
                )


@dataclass
class DatasetFormatConfig:
    """
    Configuration for dataset formatting during SFT training.
    
    Attributes:
        formatting_func: User-defined function mapping a row to a formatted string.
                        If provided, takes priority over automatic formatting.
        apply_chat_template: If True, automatically applies the model's chat template.
        input_column: Column name for input/prompt text.
        output_column: Column name for output/response text.
        system_message: Optional system message to include in chat format.
        chat_format: Fallback chat format if tokenizer has no template ("chatml", "alpaca").
    """
    formatting_func: Optional[Callable[[dict], str]] = None
    apply_chat_template: bool = False
    input_column: str = "instruction"
    output_column: str = "response"
    system_message: Optional[str] = None
    chat_format: Optional[str] = "chatml"


@dataclass
class TrainingConfig:
    """
    Configuration for the student training loop (SFT).
    
    Attributes:
        output_dir: Directory to save checkpoints.
        num_epochs: Number of training epochs.
        batch_size: Batch size per device.
        learning_rate: Specific learning rate.
        gradient_accumulation_steps: Steps to accumulate gradients.
        max_seq_length: Maximum sequence length for packing/padding.
        use_cpu: Force CPU training (slow, high RAM usage).
        gradient_checkpointing: Trade compute for memory by not storing activations.
                                Recommended for CPU or low-VRAM GPU training.
    """
    output_dir: str = "./distilled_model"
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    gradient_accumulation_steps: int = 1
    max_seq_length: int = 2048
    use_cpu: bool = False
    gradient_checkpointing: bool = True
    dataset_format: DatasetFormatConfig = field(default_factory=DatasetFormatConfig)


@dataclass
class DistillationConfig:
    """
    Configuration for knowledge distillation training.
    
    Attributes:
        teacher_model: The teacher model instance or identifier.
        student_config: Configuration for the student model.
        training_config: Configuration for the training process.
        generator_config: Configuration for data generation (optional).
        mode: Distillation mode - "white" (access to internals) or "black" (API only).
    """
    teacher_model: str
    student_config: StudentConfig
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    generator_config: GeneratorConfig = field(default_factory=GeneratorConfig)
    mode: Literal["white", "black"] = "black"


@dataclass
class ServerConfig:
    """
    Base configuration for inference server connections.
    
    Attributes:
        host: Server URL or endpoint.
        extra: Additional provider-specific connection parameters.
    """
    host: str = "http://localhost:11434"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OllamaServerConfig(ServerConfig):
    """
    Configuration specific to Ollama server connections.
    
    Attributes:
        host: Ollama server URL.
        follow_redirects: Whether to follow HTTP redirects.
        extra: Additional connection parameters.
    """
    host: str = "http://localhost:11434"
    follow_redirects: bool = True

# =============================================================================
# SIMPLIFIED API - User-facing configuration
# =============================================================================

@dataclass
class DistillationSetup:
    """
    Simplified, flat configuration for distillation with smart defaults.
    
    This is the recommended way to configure DisTool. All parameters have
    sensible defaults optimized for common use cases.
    
    Note: Server configuration (host, api_key) is now handled by Model classes
    (OllamaModel, ThirdModel, LocalModel). Training optimization (CPU/GPU) is
    inferred from the student model's device setting.
    
    Example:
        setup = DistillationSetup(output_dir="./my_model", num_epochs=5)
    """
    # === Column Mapping ===
    prompt_column: str = "prompt"
    output_column: str = "response"
    system_prompt: Optional[str] = None
    
    # === Training ===
    output_dir: str = "./distilled_model"
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    
    # === Distillation Options ===
    apply_chat_template: bool = True
    reuse_generated_dataset: bool = False
    mode: Literal["white", "black"] = "black"
    
    # === Generation Params ===
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512

    def to_generator_config(self) -> GeneratorConfig:
        """Convert to GeneratorConfig for internal use."""
        return GeneratorConfig(
            prompt_column=self.prompt_column,
            output_column=self.output_column,
            system_prompt=self.system_prompt,
        )

    def to_training_config(self, use_cpu: bool = False) -> TrainingConfig:
        """Convert to TrainingConfig for internal use."""
        return TrainingConfig(
            output_dir=self.output_dir,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            max_seq_length=self.max_seq_length,
            use_cpu=use_cpu,
            gradient_checkpointing=self.gradient_checkpointing,
        )

    def to_generation_params(self) -> GenerationParams:
        """Convert to GenerationParams for internal use."""
        return GenerationParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
