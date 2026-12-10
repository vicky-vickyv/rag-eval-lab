"""Talk to a language model. The provider is chosen in .env, not in the code.

    LLM_PROVIDER=gemini        gemini, claude or openai
    LLM_MODEL=                 optional: overrides the default model
    GEMINI_API_KEY=...         the key for the chosen provider

Each provider's package is imported only when it is used.
"""

import os
from collections.abc import Mapping
from typing import Protocol


class Generator(Protocol):
    """Anything that answers a prompt. Tests use a small fake one."""

    name: str

    def complete(self, system: str, user: str) -> str: ...


class GeminiGenerator:
    def __init__(self, api_key: str, model: str):
        from google import genai

        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system, temperature=0)
        response = self._client.models.generate_content(
            model=self._model, contents=user, config=config
        )
        return response.text or ""


class ClaudeGenerator:
    def __init__(self, api_key: str, model: str):
        import anthropic

        self.name = f"claude:{model}"
        self._model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in message.content if block.type == "text")


class OpenAIGenerator:
    def __init__(self, api_key: str, model: str):
        import openai

        self.name = f"openai:{model}"
        self._model = model
        self._client = openai.OpenAI(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return response.choices[0].message.content or ""


# provider -> (class, name of the key variable, default model)
PROVIDERS = {
    "gemini": (GeminiGenerator, "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "claude": (ClaudeGenerator, "ANTHROPIC_API_KEY", "claude-haiku-5-5"),
    "openai": (OpenAIGenerator, "OPENAI_API_KEY", "gpt-4o-mini"),
}


def make_generator(env: Mapping[str, str] | None = None) -> Generator:
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER", "").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Set LLM_PROVIDER in .env to one of: {', '.join(PROVIDERS)}")
    cls, key_name, default_model = PROVIDERS[provider]
    key = env.get(key_name, "")
    if not key:
        raise ValueError(f"Set {key_name} in .env to use the {provider} provider")
    return cls(key, env.get("LLM_MODEL") or default_model)
