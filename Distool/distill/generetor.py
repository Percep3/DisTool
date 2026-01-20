from typing import Any, Optional, Union

import datasets

from Distool.llm.backend import BackLLM
from Distool.distill.configs import GeneratorConfig, GenerationParams


class Generator:
    """
    Generator that uses a teacher LLM to produce responses for a dataset.
    
    Args:
        model_name: Provider/model string (e.g. "ollama/llama3", "openai/gpt-4").
        config: GeneratorConfig with prompt column, output column, and template settings.
        **kwargs_server: Additional arguments passed to the inference server.
    """

    def __init__(
        self,
        model_name: str,
        config: Optional[GeneratorConfig] = None,
        **kwargs_server: Any,
    ):
        self.llm_teacher = BackLLM(model_name=model_name, **kwargs_server)
        self.config = config or GeneratorConfig()

    @property
    def prompt_column(self) -> str:
        return self.config.prompt_column

    @property
    def output_column(self) -> str:
        return self.config.output_column

    @property
    def system_prompt(self) -> Optional[str]:
        return self.config.system_prompt

    @property
    def prompt_template(self) -> Optional[Union[str, Any]]:
        return self.config.prompt_template

    def _build_prompt(self, row: dict) -> Union[str, list[dict]]:
        """
        Build the prompt from a dataset row.
        
        Returns either a string (for completion) or a list of message dicts (for chat).
        """
        raw_prompt: str = row.get(self.prompt_column, "")

        # Apply template if provided
        formatted: Union[str, list[dict]]
        if self.prompt_template is not None:
            if callable(self.prompt_template):
                formatted = self.prompt_template(row)
            else:
                formatted = str(self.prompt_template).format(prompt=raw_prompt, **row)
        else:
            formatted = raw_prompt

        # If system prompt is set, convert to chat format
        if self.system_prompt:
            if isinstance(formatted, list):
                # Already chat format, prepend system message
                return [{"role": "system", "content": self.system_prompt}] + formatted
            else:
                return [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": formatted},
                ]

        return formatted

    def generate(
        self,
        dataset: datasets.Dataset,
        params: Optional[GenerationParams] = None,
    ) -> datasets.Dataset:
        """
        Generate responses for each row in the dataset.

        Args:
            dataset: A HuggingFace Dataset (single split, not DatasetDict).
            params: GenerationParams with temperature, top_p, max_tokens, and num_proc.

        Returns:
            The dataset with a new column containing generated responses.
        """
        params = params or GenerationParams()
        kwargs_generation = params.to_kwargs()

        def _generate_row(row: dict) -> dict:
            prompt = self._build_prompt(row)
            response = self.llm_teacher.generate_response(message=prompt, **kwargs_generation)
            # Handle response object (e.g., Ollama returns Message object)
            if hasattr(response, "content"):
                response_text = response.content
            elif isinstance(response, dict) and "content" in response:
                response_text = response["content"]
            else:
                response_text = str(response)
            return {self.output_column: response_text}

        return dataset.map(_generate_row, num_proc=params.num_proc)

    def generate_dataset_dict(
        self,
        dataset_dict: datasets.DatasetDict,
        params: Optional[GenerationParams] = None,
        splits: Optional[list[str]] = None,
    ) -> datasets.DatasetDict:
        """
        Generate responses for multiple splits in a DatasetDict.

        Args:
            dataset_dict: A HuggingFace DatasetDict.
            params: GenerationParams with temperature, top_p, max_tokens, and num_proc.
            splits: List of split names to process (None = all splits).

        Returns:
            The DatasetDict with generated responses added to specified splits.
        """
        params = params or GenerationParams()
        splits_to_process = splits or list(dataset_dict.keys())
        result = datasets.DatasetDict()

        for split_name in dataset_dict.keys():
            if split_name in splits_to_process:
                result[split_name] = self.generate(
                    dataset_dict[split_name],
                    params=params,
                )
            else:
                result[split_name] = dataset_dict[split_name]

        return result
        