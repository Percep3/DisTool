from typing import Any, Optional
from datasets import Dataset

from Distool.distill.configs import DistillationConfig, GenerationParams
from Distool.distill.generetor import Generator
from Distool.distill.trainer import SFTTrainerWrapper


class DisTool:
    """
    Main orchestrator for the distillation process.
    
    - Teacher: Can be any model (API or local) used for generating synthetic data.
    - Student: MUST be a local model (HuggingFace) for SFT training with weight access.
    """

    def __init__(self, config: DistillationConfig, **kwargs_server: Any):
        """
        Initialize the distillation tool.

        Args:
            config: Full distillation configuration.
            **kwargs_server: Arguments passed to the Teacher model (backend).
        
        Raises:
            ValueError: If student_config points to an API-only provider.
        """
        self.config = config
        
        # StudentConfig validates itself in __post_init__, but we add explicit check
        # to provide clearer context in case of error
        self._validate_student_config()
        
        # Initialize components
        if self.config.mode == "black":
            self.generator = Generator(
                model_name=self.config.teacher_model,
                config=self.config.generator_config,
                **kwargs_server
            )
        else:
            # TODO: Implement White Box Generator logic
            raise NotImplementedError("White box distillation not yet implemented.")

        self.trainer = SFTTrainerWrapper(
            student_config=self.config.student_config,
            training_config=self.config.training_config
        )

    def _validate_student_config(self) -> None:
        """Ensure the student model is suitable for local SFT training."""
        # Re-trigger validation (already done in dataclass __post_init__)
        # This provides a clear entry point for future custom checks
        self.config.student_config._validate_local_model()
        print(f"✓ Student model '{self.config.student_config.model_name}' validated for local SFT.")

    def _setup_chat_template(self) -> None:
        """
        Setup chat template for both Teacher (Generator) and Student (Trainer).
        
        Uses the student model's tokenizer to apply its chat template to prompts.
        This ensures consistent formatting across both generation and training phases.
        """
        from Distool.distill.utils import ChatTemplateHandler, ChatTemplateConfig
        
        # Create unified config wrapping all chat-related parameters
        chat_config = ChatTemplateConfig(
            model_name=self.config.student_config.model_name,
            input_column=self.config.generator_config.prompt_column,
            output_column=self.config.generator_config.output_column,
            system_prompt=self.config.generator_config.system_prompt
        )
        
        # Create shared handler
        handler = ChatTemplateHandler(chat_config)
        
        if not handler.has_chat_template:
            print(f"⚠ Warning: Model '{self.config.student_config.model_name}' has no chat_template. "
                  f"Falling back to {chat_config.chat_format} format.")
        
        print(f"✓ Applying chat template from '{self.config.student_config.model_name}'")
        
        # 1. Inject handler into Generator (Teacher) - uses __call__ for generation
        self.generator.config.prompt_template = handler
        
        # 2. Inject handler into Trainer (Student) - uses format_for_training
        self.config.training_config.dataset_format.formatting_func = handler.format_for_training

    def distill(
        self, 
        dataset: Dataset, 
        generation_params: Optional[GenerationParams] = None,
        reuse_generated_dataset: bool = False,
        apply_chat_template: bool = False
    ) -> str:
        """
        Execute the distillation pipeline: Generate Data -> Train Student.

        Args:
            dataset: The source dataset (prompts).
            generation_params: Parameters for the generation phase (optional).
            reuse_generated_dataset: If True, skips generation if 'output_column' exists in dataset.
            apply_chat_template: If True, applies the student model's chat template to prompts
                                 for both Teacher (generation) and Student (training).

        Returns:
            Path to the distilled student model.
        """
        # Setup chat template if requested
        if apply_chat_template:
            self._setup_chat_template()
        
        # 1. Generation Phase (Teacher)
        training_dataset = dataset
        if self.config.mode == "black":
            should_generate = True
            if reuse_generated_dataset and self.config.generator_config.output_column in dataset.column_names:
                print("Skipping generation (output column found and reuse=True).")
                should_generate = False
            
            if should_generate:
                print("Step 1: Generating synthetic data with Teacher model...")
                training_dataset = self.generator.generate(
                    dataset=dataset,
                    params=generation_params
                )
        
        # 2. Training Phase (Student)
        print("Step 2: Fine-tuning Student model...")
        output_path = self.trainer.train(training_dataset)
        
        return output_path
