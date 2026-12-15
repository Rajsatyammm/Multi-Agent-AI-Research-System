from abc import ABC, abstractmethod
from models.llm_model import Model

class BaseProviderConfiguration(ABC):

    @staticmethod
    @abstractmethod
    def initialize() -> Model:
        pass

    @staticmethod
    @abstractmethod
    def create_model(model: str):
        pass