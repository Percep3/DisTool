from typing import Any

from Distool.distill.configs import DistillationConfig


class DistilTrainer:
    """
    Trainer for knowledge distillation from teacher to student model.
    
    Args:
        config: DistillationConfig containing teacher, student, and mode.
        dataset: The dataset to use for distillation training.
    """

    def __init__(self, config: DistillationConfig, dataset: Any) -> None:
        self.config = config
        self.dataset = dataset

    @property
    def teacher_model(self) -> Any:
        return self.config.teacher_model

    @property
    def student_model(self) -> Any:
        return self.config.student_model

    @property
    def mode(self) -> str:
        return self.config.mode