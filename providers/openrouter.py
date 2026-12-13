from models.llm_model import Model
from providers.base_provider import BaseProviderConfiguration
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
import os

_ = load_dotenv()

class OpenRouterProvider(BaseProviderConfiguration):
    def initialize(self) -> Model:
        model_prefix = os.getenv("OPENROUTER_MODEL_PREFIX", "OPENROUTER_")
        writer_model_name =  os.getenv("WRITER_MODEL")
        if len(writer_model_name) == 0:
            raise Exception("Writer Model name is required, please add it in environment as Key WRITER_LLM_MODEL_NAME")
        writer_model_name = model_prefix + writer_model_name

        critic_model_name =  os.getenv("CRITIC_MODEL")
        if len(critic_model_name) == 0:
            raise Exception("Critic Model name is required, please add it in environment as Key CRITIC_LLM_MODEL_NAME")
        critic_model_name = model_prefix + critic_model_name
    
        writer = ChatOpenRouter(
            model=writer_model_name,
            max_tokens=int(os.getenv("MAX_OUTPUT_TOKEN"))
        )

        critic = ChatOpenRouter(
            model=critic_model_name,
            max_tokens=int(os.getenv("MAX_OUTPUT_TOKEN"))
        )
        return Model(writer=writer, critic=critic)
