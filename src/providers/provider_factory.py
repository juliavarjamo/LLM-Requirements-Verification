from src.providers.openai_provider import OpenAIProvider
from src.providers.anthropic_provider import AnthropicProvider
from src.providers.gemini_provider import GeminiProvider


def get_provider(provider_name):
    """
    Returns the provider implementation
    """
    providers = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "gemini": GeminiProvider,
    }

    provider_name = provider_name.lower()

    if provider_name not in providers:
        raise ValueError(f"Unsupported provider: {provider_name}")

    return providers[provider_name]()