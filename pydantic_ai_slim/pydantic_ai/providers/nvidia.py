from __future__ import annotations as _annotations

import os
from typing import overload

import httpx

from pydantic_ai import ModelProfile
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import create_async_http_client
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile, openai_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.providers import Provider

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'Please install the `openai` package to use the NVIDIA NIM provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error

_DEFAULT_BASE_URL = 'https://integrate.api.nvidia.com/v1'


class NvidiaProvider(Provider[AsyncOpenAI]):
    """Provider for NVIDIA NIM API.

    NVIDIA NIM provides access to 100+ open-weight models through an OpenAI-compatible API.
    See <https://build.nvidia.com> for available models and API key registration.

    Self-hosted NIM instances are supported via the `NVIDIA_BASE_URL` environment variable
    (e.g. `http://localhost:8000/v1`).
    """

    @property
    def name(self) -> str:
        return 'nvidia'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        provider_to_profile = {
            'meta': meta_model_profile,
            'deepseek-ai': deepseek_model_profile,
            'moonshotai': moonshotai_model_profile,
            'mistralai': mistral_model_profile,
            'google': google_model_profile,
            'microsoft': openai_model_profile,
            'qwen': qwen_model_profile,
        }

        profile = None

        if '/' in model_name:
            owner, model = model_name.lower().split('/', 1)
            if owner in provider_to_profile:
                profile = provider_to_profile[owner](model)

        # NvidiaProvider is always used with OpenAIChatModel, so apply OpenAIJsonSchemaTransformer
        # as the baseline unless the matched profile sets json_schema_transformer explicitly.
        return OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer).update(profile)

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, *, api_key: str) -> None: ...

    @overload
    def __init__(self, *, api_key: str, http_client: httpx.AsyncClient) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI | None = None) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Create a new NVIDIA NIM provider.

        Args:
            api_key: The NVIDIA API key for authentication. If not provided, the `NVIDIA_API_KEY`
                environment variable will be used if available.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `api_key` and
                `http_client` must be `None`.
            http_client: An existing `httpx.AsyncClient` to use for making HTTP requests.
        """
        self._base_url = os.getenv('NVIDIA_BASE_URL', _DEFAULT_BASE_URL)

        api_key = api_key or os.getenv('NVIDIA_API_KEY')
        if not api_key and openai_client is None:
            raise UserError(
                'Set the `NVIDIA_API_KEY` environment variable or pass it via `NvidiaProvider(api_key=...)`'
                ' to use the NVIDIA NIM provider.'
            )

        if openai_client is not None:
            self._client = openai_client
        elif http_client is not None:
            self._client = AsyncOpenAI(base_url=self._base_url, api_key=api_key, http_client=http_client)
        else:
            http_client = create_async_http_client()
            self._own_http_client = http_client
            self._http_client_factory = create_async_http_client
            self._client = AsyncOpenAI(base_url=self._base_url, api_key=api_key, http_client=http_client)

    def _set_http_client(self, http_client: httpx.AsyncClient) -> None:
        self._client._client = http_client  # pyright: ignore[reportPrivateUsage]
