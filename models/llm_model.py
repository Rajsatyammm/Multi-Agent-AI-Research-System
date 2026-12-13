from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

class Model(BaseModel):
    writer: BaseChatModel = Field(..., description="writer model")
    critic: BaseChatModel = Field(..., description="critic model")