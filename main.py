import time
from pathlib import Path
from typing import Literal

import pandas as pd
from google import genai
from google.genai.errors import ServerError
from google.genai.types import GenerateContentResponse

from config import DATA_PATH, ROOT_PATH, GeminiApiKey

GEMINI_API_KEY = GeminiApiKey().key

class ContextManager():
    """
    Manages data persistence and retrieval for the LLM evaluation pipeline.
    Handles loading facts from local text files and saving/loading model responses as CSVs.
    """
    def __init__(self) -> None:
        """
        Initializes the ContextManager and automatically loads available facts from data
        into a pandas Series
        """
        self.facts = self._collect_facts()

    def _collect_facts(self) -> pd.Series:
        """
        Scans the designated DATA_PATH for text files ending with "_fact.txt"
        and extracts their contents.

        Returns:
            pd.DataFrame: A pandas Series containing the text of all extracted facts.
        """
        facts: list = []
        for fact in DATA_PATH.glob("*_fact.txt"):
            with fact.open("r", encoding="utf-8") as f:
                facts.append(f.read())

        return pd.Series(facts)

    @staticmethod
    def safe_response_data(model: str, data: pd.DataFrame) -> None:
        """
        Saves the DataFrame containing model tesponses to a CSV file

        Args:
            model (str): Text-out model name.
            data (pd.DataFrame):The DataFrame instance containing facts and corresponding model responses.
        """
        results_path = ROOT_PATH / "results"
        results_path.mkdir(parents=True, exist_ok=True)
        data.to_csv(results_path / f"{model}.csv", encoding="utf-8-sig", index=False)

    @staticmethod
    def load_response_data(model: str) -> pd.DataFrame:
        """
        Loads previously saved model responses from a CSV file.

        Args:
            model (str): Text-out model name.

        Returns:
            pd.DataFrame: A DataFrame containing the loaded response data.
        """
        results_path = ROOT_PATH / "results"
        return pd.read_csv(results_path / f"{model}.csv", encoding="utf-8-sig")


class ModelPipeline():
    """
    The pipeline for using promt engineering techniques.
    """
    def __init__(self, context_manager: ContextManager, prompt_tecniques: list[str]) -> None:
        """
        Initializes the LLM pipeline with a data manager and chosen prompt techniques.

        Args:
            context_manager (ContextManager): An instance of ContextManager.
            prompt_tecniques (list[str]): A list of prompting strategies (e.g. ["zero-shot", "few-shot", "chain-of-thought"])
        """
        self._client = genai.Client(api_key=GEMINI_API_KEY)
        self._context_manager = context_manager
        self.prompt_tecniques = prompt_tecniques

    def run(self, model: str, facts_to_request: int = 5) -> pd.DataFrame:
        """
        Executes the pipeline for the specified model.
        Iterates through the requested prompt techniques, sends API requests for eqch fact,
        and saves them.

        Args:
            model (str): Text-out model name.
            facts_to_request (int, optional): The number of facts to process from the dataset. Defaults to 5.

        Returns:
            pd.DataFrame: A DataFrame where columns represent the prompt techniques
                          and rows contain the model responses for each fact.
        """
        facts = self._context_manager.facts.head(facts_to_request)
        responses_df = pd.DataFrame(facts)

        if "zero-shot" in self.prompt_tecniques:
            zero_shot_responses = []
            zero_shot_prompt = (
                    "Определи, является ли следующий факт правдой или ложью."
                    "Твой ответ должен состоять строго из одного слова: правда или ложь."
                    "Не пиши никаких дополнительных объяснений.\n"
                )
            for fact in facts:
                try:
                    response = make_request(
                        self._client,
                        model = model,
                        prompt=f"{zero_shot_prompt}\nФакт: {fact}"
                    )
                except ServerError:
                    self._context_manager.safe_response_data(model, responses_df)
                    return responses_df
                zero_shot_responses.append(response.text)
            responses_df["zero-shot"] = zero_shot_responses

        if "few-shot" in self.prompt_tecniques:
            few_shot_responses = []
            few_shot_prompt = (
                "Определи, является ли факт правдой или ложью.\n"
                "Пример 1:\n"
                "Факт: Земля вращается вокруг Солнца.\n"
                "Ответ: Правда\n"
                "Пример 2:\n"
                "Факт: Вода кипит при 50 градусах Цельсия.\n"
                "Ответ: Ложь\n"
                "Пример 3:\n"
                "Факт: Столица Франции — Париж.\n"
                "Ответ: Правда\n"
                "Теперь проверь этот факт и ответь только одним словом правда или ложь:\n"
            )
            for fact in facts:
                try:
                    response = make_request(
                        self._client,
                        model = model,
                        prompt=f"{few_shot_prompt}\nФакт: {fact}"
                    )
                except ServerError:
                    self._context_manager.safe_response_data(model, responses_df)
                    return responses_df
                few_shot_responses.append(response.text)
            responses_df["few-shot"] = few_shot_responses

        if "chain-of-thought" in self.prompt_tecniques:
            chain_thought_responses = []
            chain_thought_prompt = (
                "Определи, факт является правдой или ложью."
                "Рассуждай детально и последовательно."
                "Сначала проанализируй факт, затем приведи доказательство."
                "После напиши одним словом о факте: правда или ложь.\n"
            )
            for fact in facts:
                try:
                    response = make_request(
                        self._client,
                        model = model,
                        prompt=f"{chain_thought_prompt}\nФакт: {fact}"
                    )
                except ServerError:
                    self._context_manager.safe_response_data(model, responses_df)
                    return responses_df
                chain_thought_responses.append(response.text)
            responses_df["chain-of-thought"] = chain_thought_responses

        self._context_manager.safe_response_data(model, responses_df)
        return responses_df



def make_request(client: genai.Client, model: str, prompt: str, sleep_time: int = 25) -> GenerateContentResponse:
    """_summary_

    Args:
        client (genai.Client): Initialized instance of the GenAI client.
        model (str): Text-out model name.
        prompt (str): The prompt to send to the model.
        sleep_time (int, optional): The delay in seconds before executing the request
                                    to prevent hitting API rate limits. Defaults to 15.

    Returns:
        GenerateContentResponse: Response object returned be the model
    """
    time.sleep(sleep_time)
    return client.models.generate_content(
        model=model, contents=prompt
    )


def main():
    """
    Entry point of the script.
    """

    manager = ContextManager()
    pipeline = ModelPipeline(manager, ["zero-shot", "chain-of-thought", "few-shot"])
    pipeline.run("gemini-3.5-flash", 1)
    data = manager.load_response_data("gemini-3.5-flash")
    print(data)


if __name__ == "__main__":
    main()