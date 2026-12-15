from enums.supported_provider import SupportedProvider
from providers.aws import AWSProvider
from providers.openrouter import OpenRouterProvider

class ModelProviderFactory():

    @staticmethod
    def get_provider(provider: SupportedProvider):
        if provider == SupportedProvider.AWS_BEDROCK:
            return AWSProvider()
        elif provider == SupportedProvider.OPENROUTER:
            return OpenRouterProvider()