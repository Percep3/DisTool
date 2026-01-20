import datasets
from Distool.distill import DisTool, DistillationSetup, Model

# 1. Load your dataset
ds = datasets.load_dataset("Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b",  'stage1', split="train[:1%]")
ds = ds.select(range(10))  # Use 10 samples for testing

# 2. Define teacher and student as Model objects
teacher = Model(name="ollama/gpt-oss:20b", host="http://localhost:11434")

student = Model(name="google/gemma-3-1b-it", device="cpu", quantization=None)

# 3. Create DisTool and distill!
tool = DisTool(
    teacher=teacher,
    student=student,
    dataset=ds,
    setup=DistillationSetup(
        prompt_column="input",
        output_column="output",
        reuse_generated_dataset=True,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=512,
    )
)

tool.distill()