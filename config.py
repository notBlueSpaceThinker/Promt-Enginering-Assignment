from pathlib import Path

from environs import Env


ROOT_PATH = Path(__file__).parent
DATA_PATH = ROOT_PATH / "data"

class GeminiApiKey():
    def __init__(self) -> None:
        self.__key = self._load_key()

    def _load_key(self) -> None:
        env = Env()
        env.read_env(ROOT_PATH / ".env")

        return env("GEMINI_API_KEY")

    @property
    def key(self):
        return self.__key
