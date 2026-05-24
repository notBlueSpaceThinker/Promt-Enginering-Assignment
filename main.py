from typing import Literal
from config import GeminiApiKey, DATA_PATH
from google import genai
from google.genai.types import GenerateContentResponse
import pandas as pd
from pathlib import Path


GEMINI_API_KEY = GeminiApiKey().key

class ContextManager():
    def __init__(self) -> None:
        self.facts = self._collect_facts()

    def _collect_facts(self) -> pd.DataFrame:
        facts: list = []
        for fact in DATA_PATH.glob("*_fact.txt"):
            with fact.open("r", encoding="utf-8") as f:
                facts.append(f.read())

        return pd.DataFrame(facts)


class ModelPipeline():
    def __init__(self, context_manager: ContextManager, models: list[str], prompt_tecniques: list[str]) -> None:
        """

        Args:
            context_manager (ContextManager): ContextManager
            models (list[str]): _description_
            prompt_tecniques (list[str]): _description_
        """
        self._client = genai.Client(api_key=GEMINI_API_KEY)
        self._context_manager = context_manager
        self.models = models
        self.prompt_tecniques = prompt_tecniques

def make_request(client: genai.Client, model: str, prompt: str) -> GenerateContentResponse:
    """_summary_

    Args:
        model (_type_): _description_
        contents (_type_): _description_

    Returns:
        _type_: _description_
    """
    return client.models.generate_content(
        model=model, contents=prompt
    )


def main():
    manager = ContextManager()
    print(manager.facts)


if __name__ == "__main__":
    main()
