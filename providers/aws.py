from providers.base_provider import BaseProviderConfiguration
from models.llm_model import Model
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
import os

_ = load_dotenv()

class AWSProvider(BaseProviderConfiguration):

    @staticmethod
    def create_model(model: str):
        return ChatBedrockConverse(
            model=model,
            region_name=os.getenv("AWS_DEFAULT_REGION"),
            max_tokens=int(os.getenv("MAX_OUTPUT_TOKEN")),
            disable_streaming=False if int(os.getenv("STREAMING")) == 0 else True
        )

    @staticmethod
    def initialize() -> Model:

        aws_model_prefix = os.getenv("AWS_MODEL_PREFIX", "AWS_")
        writer_model_name =  os.getenv("WRITER_MODEL")
        if len(writer_model_name) == 0:
            raise Exception("Writer Model name is required, please add it in environment as Key WRITER_LLM_MODEL_NAME")
        writer_model_name = f"{aws_model_prefix}{writer_model_name}"

        critic_model_name =  os.getenv("CRITIC_MODEL")
        if len(critic_model_name) == 0:
            raise Exception("Critic Model name is required, please add it in environment as Key CRITIC_LLM_MODEL_NAME")
        critic_model_name = f"{aws_model_prefix}{critic_model_name}"
        
        writer = AWSProvider.create_model(model=writer_model_name)
        critic = AWSProvider.create_model(model=critic_model_name)

        return Model(critic=critic, writer=writer)