from Distool.distill import DisTool, DistillationConfig, GeneratorConfig, StudentConfig
import datasets

from Distool.distill.configs import TrainingConfig

# 1. Setup Configs
gen_config = GeneratorConfig(prompt_column="input", output_column="output")
student_config = StudentConfig(model_name="google/gemma-3-1b-it")

# CPU training requires aggressive memory optimization
training_config = TrainingConfig(
    use_cpu=True,
    batch_size=1,                   # Reduce for CPU RAM limits
    gradient_accumulation_steps=4,  # Simulate batch_size=4
    max_seq_length=512,             # Lower context to reduce memory
    gradient_checkpointing=True,    # Trade speed for memory
    num_epochs=1,                   # 1 epoch for testing
)
    

main_config = DistillationConfig(
    teacher_model="ollama/gpt-oss:20b",
    student_config=student_config,
    training_config=training_config,
    generator_config=gen_config,
    mode="black"
)

# 2. Run Distillation
tool = DisTool(main_config, host="http://172.25.130.175:11434")

# 3. load dataset

ds = datasets.load_dataset("Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b", 'stage1', split="train[:1%]")
#use only 10 samples for testing
ds = ds.select(range(10))

# 4. Start distillation
tool.distill(dataset=ds, reuse_generated_dataset=True, apply_chat_template=True)