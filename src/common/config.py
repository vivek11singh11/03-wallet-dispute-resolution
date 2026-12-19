import os
from enum import Enum
from typing import Type, TypeVar
from dotenv import load_dotenv
from litellm import completion
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

class ModelProfile(str, Enum):
    LOCAL_FAST = "ollama/qwen3:8b"            # Zero-cost local open-weight model
    CLOUD_FAST = "gemini/gemini-2.5-flash"    # Fast cloud model (swap to gpt-4o-mini if preferred)
    CLOUD_REASONING = "openrouter/deepseek/deepseek-r1"  # Explicit CoT reasoning model

def generate_text(
    prompt: str,
    profile: ModelProfile = ModelProfile.LOCAL_FAST,
    system_prompt: str = "You are a precise enterprise AI assistant.",
    temperature: float = 0.1,
) -> dict:
    """Calls any local or cloud model via LiteLLM and returns response + telemetry metadata."""
    response = completion(
        model=profile.value,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        api_base=os.getenv("OLLAMA_API_BASE") if profile.value.startswith("ollama/") else None,
    )
    return {
        "model": profile.value,
        "content": response.choices[0].message.content,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }

def generate_structured(
    prompt: str,
    schema: Type[T],
    profile: ModelProfile = ModelProfile.LOCAL_FAST,
    system_prompt: str = "Extract structured data strictly matching the requested JSON schema.",
) -> T:
    """Forces the LLM to return validated Pydantic objects."""
    response = completion(
        model=profile.value,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        response_format=schema,
        temperature=0.0,
        api_base=os.getenv("OLLAMA_API_BASE") if profile.value.startswith("ollama/") else None,
    )
    return schema.model_validate_json(response.choices[0].message.content)
