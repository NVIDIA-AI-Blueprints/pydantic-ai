import re

import httpx
import pytest
from pytest_mock import MockerFixture

from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, openai_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.providers.nvidia import NvidiaProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def test_nvidia_provider():
    provider = NvidiaProvider(api_key='nvapi-test-key')
    assert provider.name == 'nvidia'
    assert provider.base_url == 'https://integrate.api.nvidia.com/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'nvapi-test-key'


def test_nvidia_provider_custom_base_url(env: TestEnv) -> None:
    env.set('NVIDIA_BASE_URL', 'http://localhost:8000/v1')
    provider = NvidiaProvider(api_key='nvapi-test-key')
    assert provider.base_url == 'http://localhost:8000/v1'


def test_nvidia_provider_need_api_key(env: TestEnv) -> None:
    env.remove('NVIDIA_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `NVIDIA_API_KEY` environment variable or pass it via `NvidiaProvider(api_key=...)`'
            ' to use the NVIDIA NIM provider.'
        ),
    ):
        NvidiaProvider()


def test_nvidia_provider_pass_http_client() -> None:
    http_client = httpx.AsyncClient()
    provider = NvidiaProvider(http_client=http_client, api_key='nvapi-test-key')
    assert provider.client._client == http_client  # type: ignore[reportPrivateUsage]


def test_nvidia_pass_openai_client() -> None:
    openai_client = openai.AsyncOpenAI(api_key='nvapi-test-key')
    provider = NvidiaProvider(openai_client=openai_client)
    assert provider.client == openai_client


def test_nvidia_provider_model_profile(mocker: MockerFixture):
    provider = NvidiaProvider(api_key='nvapi-test-key')

    ns = 'pydantic_ai.providers.nvidia'
    meta_model_profile_mock = mocker.patch(f'{ns}.meta_model_profile', wraps=meta_model_profile)
    deepseek_model_profile_mock = mocker.patch(f'{ns}.deepseek_model_profile', wraps=deepseek_model_profile)
    mistral_model_profile_mock = mocker.patch(f'{ns}.mistral_model_profile', wraps=mistral_model_profile)
    moonshotai_model_profile_mock = mocker.patch(f'{ns}.moonshotai_model_profile', wraps=moonshotai_model_profile)
    qwen_model_profile_mock = mocker.patch(f'{ns}.qwen_model_profile', wraps=qwen_model_profile)
    openai_model_profile_mock = mocker.patch(f'{ns}.openai_model_profile', wraps=openai_model_profile)

    meta_profile = provider.model_profile('meta/llama-3.1-70b-instruct')
    meta_model_profile_mock.assert_called_with('llama-3.1-70b-instruct')
    assert meta_profile is not None
    assert meta_profile.json_schema_transformer == InlineDefsJsonSchemaTransformer

    deepseek_profile = provider.model_profile('deepseek-ai/deepseek-r1')
    deepseek_model_profile_mock.assert_called_with('deepseek-r1')
    assert deepseek_profile is not None
    assert deepseek_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    mistral_profile = provider.model_profile('mistralai/mistral-nemo-12b-instruct')
    mistral_model_profile_mock.assert_called_with('mistral-nemo-12b-instruct')
    assert mistral_profile is not None
    assert mistral_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    moonshotai_profile = provider.model_profile('moonshotai/kimi-k2-instruct')
    moonshotai_model_profile_mock.assert_called_with('kimi-k2-instruct')
    assert moonshotai_profile is not None
    assert moonshotai_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    qwen_profile = provider.model_profile('qwen/qwen3-next-80b-a3b-instruct')
    qwen_model_profile_mock.assert_called_with('qwen3-next-80b-a3b-instruct')
    assert qwen_profile is not None
    assert qwen_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    microsoft_profile = provider.model_profile('microsoft/phi-4-mini-instruct')
    openai_model_profile_mock.assert_called_with('phi-4-mini-instruct')
    assert microsoft_profile is not None
    assert microsoft_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    # nvidia-owned model (no special profile — falls back to OpenAI defaults)
    nvidia_profile = provider.model_profile('nvidia/llama-3.3-nemotron-super-49b-v1.5')
    assert nvidia_profile is not None
    assert nvidia_profile.json_schema_transformer == OpenAIJsonSchemaTransformer

    # unknown owner also falls back
    unknown_profile = provider.model_profile('unknown-org/some-model')
    assert unknown_profile is not None
    assert unknown_profile.json_schema_transformer == OpenAIJsonSchemaTransformer
