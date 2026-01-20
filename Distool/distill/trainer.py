from typing import Optional, Any
from datasets import Dataset
from Distool.distill.configs import StudentConfig, TrainingConfig, DatasetFormatConfig
from Distool.distill.utils import log_info, log_success, log_debug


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
            log_info("Formatting dataset using user-defined formatting_func...")
            def user_format(row):
                return {"text": fmt_config.formatting_func(row)}
            return dataset.map(user_format)

        # 2. Check for simple concatenation (no template)
        if not fmt_config.apply_chat_template:
            log_info("Formatting dataset with simple concatenation...")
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
        
        log_info(f"Formatting dataset with chat_template from {self.student_config.model_name}...")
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
        log_info(f"Starting training for {self.student_config.model_name}")
        log_info(f"Params: Epochs={self.training_config.num_epochs}, batch={self.training_config.batch_size}")
        log_info(f"Dataset size: {len(dataset)}")
        
        # Step 1: Format dataset
        formatted_dataset = self.format_dataset(dataset)
        log_debug(f"Dataset formatted. Sample: {formatted_dataset[0]['text'][:150]}...")
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig
            from trl import SFTTrainer, SFTConfig
        except ImportError as exc:
            raise ImportError(
                "transformers, trl, and torch are required for SFT. "
                "Install with: pip install transformers trl torch"
            ) from exc

        tokenizer = self._load_tokenizer()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        use_cuda = torch.cuda.is_available() and not self.training_config.use_cpu
        dtype = (
            torch.bfloat16
            if use_cuda and torch.cuda.is_bf16_supported()
            else torch.float16
            if use_cuda
            else torch.float32
        )

        quant_bits = self.student_config.quantization
        if self.training_config.use_cpu and quant_bits in (4, 8):
            raise ValueError(
                "Quantization (4/8-bit) is not supported with use_cpu=True. "
                "Disable quantization or set use_cpu=False to use GPU."
            )
        quant_config = None
        if quant_bits in (4, 8):
            quant_config = BitsAndBytesConfig(
                load_in_4bit=quant_bits == 4,
                load_in_8bit=quant_bits == 8,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        model = AutoModelForCausalLM.from_pretrained(
            self.student_config.model_name,
            trust_remote_code=True,
            dtype=dtype if use_cuda else None,
            device_map="auto" if use_cuda else None,
            quantization_config=quant_config,
        )

        if self.training_config.use_cpu:
            model.to("cpu")

        if self.student_config.use_lora:
            try:
                from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            except ImportError as exc:
                raise ImportError(
                    "peft is required for LoRA training. Install with: pip install peft"
                ) from exc
            if quant_config is not None:
                model = prepare_model_for_kbit_training(model)
            lora_config = LoraConfig(
                r=self.student_config.lora_rank,
                lora_alpha=self.student_config.lora_alpha,
                target_modules=self.student_config.target_modules,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

        training_args = SFTConfig(
            output_dir=self.training_config.output_dir,
            num_train_epochs=self.training_config.num_epochs,
            per_device_train_batch_size=self.training_config.batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            logging_steps=10,
            save_strategy="no",
            bf16=use_cuda and torch.cuda.is_bf16_supported(),
            fp16=use_cuda and not torch.cuda.is_bf16_supported(),
            no_cuda=self.training_config.use_cpu,
            gradient_checkpointing=self.training_config.gradient_checkpointing,
            report_to=[],
            dataset_text_field="text",
            max_length=self.training_config.max_seq_length,
            packing=False,
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=formatted_dataset,
            processing_class=tokenizer,
        )

        trainer.train()
        trainer.save_model(self.training_config.output_dir)
        
        log_success(f"Training complete. Model saved to {self.training_config.output_dir}")
        return self.training_config.output_dir
