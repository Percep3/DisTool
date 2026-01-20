from typing import Optional
from datasets import Dataset

from Distool.distill.utils import log_info, log_success, log_warning, log_step
from Distool.distill.configs import (
    DistillationSetup,
    StudentConfig,
)
from Distool.distill.generetor import Generator
from Distool.distill.trainer import SFTTrainerWrapper
from Distool.llm.models import (
    Model, 
    BaseModel, 
    LocalModel,
    ModelType,
)


def _ensure_model(model: ModelType, **kwargs) -> BaseModel:
    """Convert string to Model instance if needed."""
    if isinstance(model, str):
        return Model(model, **kwargs)
    return model


class DisTool:
    """
    Main orchestrator for the distillation process.
    
    Simplified API:
        tool = DisTool(teacher, student, dataset)
        tool.distill()
    
    - Teacher: Can be any model (API or local) used for generating synthetic data.
      Pass a string like "ollama/llama3:70b" or an OllamaModel/ThirdModel instance.
    - Student: MUST be a local model (HuggingFace) for SFT training with weight access.
      Pass a string like "google/gemma-2b" or a LocalModel instance.
    
    Example:
        >>> from Distool.distill import DisTool
        >>> from Distool.llm.models import OllamaModel, LocalModel
        >>> 
        >>> # Simple string API
        >>> tool = DisTool(
        ...     teacher="ollama/llama3:70b",
        ...     student="google/gemma-3-1b-it",
        ...     dataset=my_dataset
        ... )
        >>> tool.distill()
        >>> 
        >>> # Or with explicit Model objects for more control
        >>> teacher = OllamaModel("llama3:70b", host="http://myserver:11434")
        >>> student = LocalModel("google/gemma-2b", device="cuda", quantization=4)
        >>> tool = DisTool(teacher, student, dataset)
        >>> tool.distill()
    """

    def __init__(
        self, 
        teacher: ModelType, 
        student: ModelType, 
        dataset: Dataset,
        setup: Optional[DistillationSetup] = None,
    ):
        """
        Initialize the distillation tool with minimal configuration.

        Args:
            teacher: Teacher model - string or OllamaModel/ThirdModel instance.
            student: Student model - string or LocalModel instance.
            dataset: The source dataset containing prompts.
            setup: Optional DistillationSetup for customization. If None, uses defaults.
        
        Raises:
            ValueError: If student model is an API-only provider.
        """
        self.setup = setup or DistillationSetup()
        self.dataset = dataset
        
        # Convert strings to Model instances
        self.teacher = _ensure_model(teacher)
        self.student = _ensure_model(student)
        
        # Validate student is local
        self._validate_student()
        
        # Extract student config from LocalModel or create from string
        if isinstance(self.student, LocalModel):
            self._student_config = self.student.to_student_config()
        else:
            # Fallback for unexpected model types
            self._student_config = StudentConfig(model_name=self.student.model_id)
        
        # Determine if CPU training based on student device
        use_cpu = False
        if isinstance(self.student, LocalModel):
            use_cpu = self.student.device == "cpu"
        
        # Build training config
        self._training_config = self.setup.to_training_config(use_cpu=use_cpu)
        self._generator_config = self.setup.to_generator_config()
        
        # Initialize components
        if self.setup.mode == "black":
            self.generator = Generator(
                model=self.teacher,
                config=self._generator_config,
            )
        else:
            raise NotImplementedError("White box distillation not yet implemented.")

        self.trainer = SFTTrainerWrapper(
            student_config=self._student_config,
            training_config=self._training_config
        )
        
        # Store generation params from setup
        self._generation_params = self.setup.to_generation_params()

    def _validate_student(self) -> None:
        """Ensure the student model is suitable for local SFT training."""
        if not self.student.is_local():
            raise ValueError(
                f"Student model must be a local model for SFT training. "
                f"Got '{self.student.model_id}' of type '{self.student.provider_type}'. "
                f"Use a HuggingFace model ID or LocalModel instance."
            )
        log_success(f"Student model '{self.student.model_id}' validated for local SFT.")

    def _setup_chat_template(self) -> None:
        """
        Setup chat template for both Teacher (Generator) and Student (Trainer).
        
        Uses the student model's tokenizer to apply its chat template to prompts.
        This ensures consistent formatting across both generation and training phases.
        """
        from Distool.distill.utils import ChatTemplateHandler, ChatTemplateConfig
        
        # Create unified config wrapping all chat-related parameters
        chat_config = ChatTemplateConfig(
            model_name=self.student.model_id,
            input_column=self._generator_config.prompt_column,
            output_column=self._generator_config.output_column,
            system_prompt=self._generator_config.system_prompt
        )
        
        # Create shared handler
        handler = ChatTemplateHandler(chat_config)
        
        if not handler.has_chat_template:
            log_warning(f"Model '{self.student.model_id}' has no chat_template. "
                        f"Falling back to {chat_config.chat_format} format.")
        
        log_success(f"Applying chat template from '{self.student.model_id}'")
        
        # 1. Inject handler into Generator (Teacher) - uses __call__ for generation
        self.generator.config.prompt_template = handler
        
        # 2. Inject handler into Trainer (Student) - uses format_for_training
        self._training_config.dataset_format.formatting_func = handler.format_for_training

    def distill(self) -> str:
        """
        Execute the distillation pipeline: Generate Data -> Train Student.

        This method uses all configuration from the DistillationSetup provided
        during initialization. No arguments needed!

        Returns:
            Path to the distilled student model.
        """
        # Setup chat template if requested
        if self.setup.apply_chat_template:
            self._setup_chat_template()
        
        # 1. Generation Phase (Teacher)
        training_dataset = self.dataset
        if self.setup.mode == "black":
            should_generate = True
            output_col = self._generator_config.output_column
            if self.setup.reuse_generated_dataset and output_col in self.dataset.column_names:
                log_info("Skipping generation (output column found and reuse=True).")
                should_generate = False
            
            if should_generate:
                log_step(1, "Generating synthetic data with Teacher model...")
                training_dataset = self.generator.generate(
                    dataset=self.dataset,
                    params=self._generation_params
                )
        
        # 2. Training Phase (Student)
        log_step(2, "Fine-tuning Student model...")
        output_path = self.trainer.train(training_dataset)
        
        return output_path
