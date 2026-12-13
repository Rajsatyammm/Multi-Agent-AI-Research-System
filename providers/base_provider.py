from abc import ABC, abstractmethod
from models.llm_model import Model

class BaseProviderConfiguration(ABC):

    @abstractmethod
    def initialize() -> Model:
        pass