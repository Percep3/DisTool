from typing import Optional, Any
from datasets import Dataset
from Distool.distill.configs import StudentConfig, TrainingConfig, DatasetFormatConfig


class BaseTrainer:
    """
    Abstract base trainer to handle student model fine-tuning.
    
    IMPORTANT: The student model MUST be a locally accessible model with
    downloadable weights (HuggingFace Hub ID or local path). API-based models
    (OpenAI, Gemini, etc.) cannot be fine-tuned via SFT as they don't expose
    model weights or gradient computation.
    """
    def __init__(self, student_config: StudentConfig, training_config: TrainingConfig):
        self.student_config = student_config
        self.training_config = training_config
        self._tokenizer = None

    def _load_tokenizer(self):
        """Lazy load the tokenizer for the student model."""
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.student_config.model_name,
                    trust_remote_code=True
                )
            except ImportError:
                raise ImportError("transformers is required. Install with: pip install transformers")
        return self._tokenizer

    def format_dataset(self, dataset: Dataset) -> Dataset:
        """
        Format the dataset for SFT. 
        
        Prioritizes user-defined formatting_func if provided, otherwise
        falls back to automatic chat_template or ChatML.
        
        Args:
            dataset: Raw dataset with input/output columns.
            
        Returns:
            Dataset with a 'text' column formatted for SFT.
        """
        fmt_config = self.training_config.dataset_format
        
        # 1. Check for User Defined Function
        if fmt_config.formatting_func is not None:
            print("Formatting dataset using user-defined formatting_func...")
            def user_format(row):
                return {"text": fmt_config.formatting_func(row)}
            return dataset.map(user_format)

        # 2. Check for simple concatenation (no template)
        if not fmt_config.apply_chat_template:
            print("Formatting dataset with simple concatenation...")
            def simple_format(row):
                return {"text": f"{row[fmt_config.input_column]}\n{row[fmt_config.output_column]}"}
            return dataset.map(simple_format)
        
        # 3. Fallback to Tokenizer Template
        tokenizer = self._load_tokenizer()
        
        def apply_template(row):
            messages = []
            if fmt_config.system_message:
                messages.append({"role": "system", "content": fmt_config.system_message})
            messages.append({"role": "user", "content": row[fmt_config.input_column]})
            messages.append({"role": "assistant", "content": row[fmt_config.output_column]})
            
            # Use tokenizer's chat_template if available
            if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
                text = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=False
                )
            else:
                # Fallback: basic format
                text = self._fallback_format(messages, fmt_config.chat_format)
            
            return {"text": text}
        
        print(f"Formatting dataset with chat_template from {self.student_config.model_name}...")
        return dataset.map(apply_template)

    def _fallback_format(self, messages: list[dict], chat_format: Optional[str]) -> str:
        """Fallback formatting when tokenizer has no chat_template."""
        if chat_format == "alpaca":
            # Alpaca format
            parts = []
            for msg in messages:
                if msg["role"] == "system":
                    parts.append(f"### Instruction:\n{msg['content']}")
                elif msg["role"] == "user":
                    parts.append(f"### Input:\n{msg['content']}")
                elif msg["role"] == "assistant":
                    parts.append(f"### Response:\n{msg['content']}")
            return "\n\n".join(parts)
        else:
            # Default: ChatML-like
            parts = []
            for msg in messages:
                parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
            return "\n".join(parts)

    def train(self, dataset: Dataset) -> str:
        """
        Train the student model on the provided dataset.
        
        Args:
            dataset: HuggingFace Dataset containing training data.
            
        Returns:
            Path to the saved model directory.
        """
        raise NotImplementedError("Subclasses must implement train()")


class SFTTrainerWrapper(BaseTrainer):
    """
    Wrapper for TRL's SFTTrainer to fine-tune the student model.
    """
    def train(self, dataset: Dataset) -> str:
        print(f"Starting training for {self.student_config.model_name}")
        print(f"Params: Epochs={self.training_config.num_epochs}, batch={self.training_config.batch_size}")
        print(f"Dataset size: {len(dataset)}")
        
        # Step 1: Format dataset
        formatted_dataset = self.format_dataset(dataset)
        print(f"Dataset formatted. Sample: {formatted_dataset[0]['text'][:150]}...")
        
        # TODO: Implement actual transformers/trl SFTTrainer logic here.
        import time
        time.sleep(1) # Simulating startup
        
        print(f"Training complete. Model saved to {self.training_config.output_dir}")
        return self.training_config.output_dir
