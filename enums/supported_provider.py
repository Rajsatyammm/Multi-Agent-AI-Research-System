from enum import Enum, auto

class SupportedProvider(Enum):
    AWS_BEDROCK = auto()
    OPENROUTER = auto()

    @staticmethod
    def value(name: str):
        name = name.lower()
        if name == "aws":
            return SupportedProvider.AWS_BEDROCK
        elif name == "openrouter":
            return SupportedProvider.OPENROUTER
        else:
            raise Exception("Invalid value")