from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from statgpt.common.config import EmbeddingModelsEnum, LLMModelsEnum, ReasoningEffortEnum
from statgpt.common.schemas import EmbeddingsModelConfig, LLMModelConfig
from statgpt.common.utils.models import get_chat_model, get_embeddings_model
from statgpt.common.vectorstore.embeddings import EmbeddingModels

_LLM = LLMModelsEnum.GPT_5_4_2026_03_05
_LLM_ENV_VAR = "LLM_MODELS_GPT_5_4_2026_03_05"
_EMBEDDINGS = EmbeddingModelsEnum.TEXT_EMBEDDING_3_LARGE
_EMBEDDINGS_ENV_VAR = "EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE"
_DIAL_URL = "https://dial.example.com"


def _llm_config() -> LLMModelConfig:
    return LLMModelConfig(deployment=_LLM, reasoning_effort=ReasoningEffortEnum.NONE, temperature=0)


class TestDeploymentId:
    @pytest.mark.parametrize(
        "model, env_var, env_value, expected",
        [
            (_LLM, _LLM_ENV_VAR, "azure.gpt-5.4", "azure.gpt-5.4"),
            (_LLM, _LLM_ENV_VAR, None, "gpt-5.4-2026-03-05"),
            (_LLM, _LLM_ENV_VAR, "", "gpt-5.4-2026-03-05"),
            (
                _EMBEDDINGS,
                _EMBEDDINGS_ENV_VAR,
                "azure.text-embedding-3-large",
                "azure.text-embedding-3-large",
            ),
            (_EMBEDDINGS, _EMBEDDINGS_ENV_VAR, None, "text-embedding-3-large"),
            (_EMBEDDINGS, _EMBEDDINGS_ENV_VAR, "", "text-embedding-3-large"),
        ],
        ids=["llm-set", "llm-unset", "llm-empty", "emb-set", "emb-unset", "emb-empty"],
    )
    def test_deployment_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model: LLMModelsEnum | EmbeddingModelsEnum,
        env_var: str,
        env_value: str | None,
        expected: str,
    ) -> None:
        if env_value is None:
            monkeypatch.delenv(env_var, raising=False)
        else:
            monkeypatch.setenv(env_var, env_value)

        assert model.deployment_id == expected


class TestClientDeployment:
    def test_chat_model_calls_overriding_deployment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_LLM_ENV_VAR, "azure.gpt-5.4")
        config = _llm_config()

        chat_model = get_chat_model(api_key="key", model_config=config, azure_endpoint=_DIAL_URL)

        assert chat_model.deployment_name == "azure.gpt-5.4"
        assert config.deployment is _LLM

    def test_embeddings_model_calls_overriding_deployment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_EMBEDDINGS_ENV_VAR, "azure.text-embedding-3-large")
        config = EmbeddingsModelConfig(deployment=_EMBEDDINGS)

        embeddings = get_embeddings_model(
            api_key="key", model_config=config, azure_endpoint=_DIAL_URL
        )

        assert embeddings.deployment == "azure.text-embedding-3-large"
        assert config.deployment is _EMBEDDINGS


class TestEmbeddingModels:
    @staticmethod
    def _embedding_models() -> EmbeddingModels:
        models = EmbeddingModels()
        # A known length skips the embeddings call that measures it.
        models.length_cache["text-embedding-3-large"] = 3072
        return models

    async def test_renamed_deployment_keeps_logical_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_EMBEDDINGS_ENV_VAR, "azure.text-embedding-3-large")

        model = await self._embedding_models().get(
            model_name="text-embedding-3-large", auth_context=MagicMock(api_key="key")
        )

        assert model.name == "text-embedding-3-large"
        assert model.model.deployment == "azure.text-embedding-3-large"
        assert model.embedding_length == 3072

    async def test_deployment_id_is_not_a_model_name(self) -> None:
        with pytest.raises(ValueError, match="Unknown model name: azure.text-embedding-3-large"):
            await self._embedding_models().get(
                model_name="azure.text-embedding-3-large", auth_context=MagicMock(api_key="key")
            )


class TestLLMConfigKeepsLogicalName:
    def test_deployment_id_is_rejected_as_model_name(self) -> None:
        with pytest.raises(ValidationError, match="gpt-5.4-2026-03-05"):
            LLMModelConfig(
                deployment="azure.gpt-5.4", reasoning_effort=ReasoningEffortEnum.NONE, temperature=0
            )

    def test_gpt_5_rules_apply_to_renamed_deployment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_LLM_ENV_VAR, "azure.gpt-5.4")

        with pytest.raises(ValidationError, match="reasoning_effort is required for GPT-5 models"):
            LLMModelConfig(deployment=_LLM, temperature=0)
