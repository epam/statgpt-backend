## Context

`LLMModelsEnum` (`statgpt/common/config/llm_models.py`) lists the supported LLMs by logical name. Its `deployment_id` property returns `os.getenv(f"LLM_MODELS_{self.name}", self.value)`, and `get_chat_model` (`statgpt/common/utils/models.py`) passes it to `AzureChatOpenAI` as `azure_deployment`. Config validation and `is_gpt_5_family` use the enum member. Token usage, call durations and the pricing lookup of an LLM call use the deployment id that was called (`LLMCallDurationCallback` and the token usage callback in `statgpt/common/utils/callbacks.py`, and `deployment_id` in `statgpt/admin/services/discovery_summarization.py`), because DIAL prices a deployment by its id.

`EmbeddingModelsEnum` lists one model, `text-embedding-3-large`, and has no such property. `get_embeddings_model` passes `model_config.deployment.value` as `azure_deployment`. It is the only place that builds an embeddings client. `EmbeddingModels` (`statgpt/common/vectorstore/embeddings.py`) builds it from the channel's `llm_model` and keeps the logical name as `EmbeddingModel.name`, which the vector store writes into an index export, compares on import, and records with each embeddings call duration.

## Goals / Non-Goals

**Goals:**
- One env var per embeddings model that sets its DIAL deployment id, with the same naming and fallback as the LLM env vars.

**Non-Goals:**
- Letting a config name a DIAL deployment id directly.
- Changing how token usage or call durations name the deployment. With both env vars set, the call durations list the LLM by its called deployment id (`azure.gpt-5.4`) and the embeddings model by its logical name (`text-embedding-3-large`). The mix is accepted: no pricing or usage report depends on the embeddings duration name, and changing it would touch the vector store for no reader's benefit.
- Checking that the overriding deployment serves the same model.

## Decisions

### D1: A `deployment_id` property on `EmbeddingModelsEnum`, read by `get_embeddings_model`
It mirrors `LLMModelsEnum.deployment_id`, so both model types follow one rule, and a future embeddings model gets its env var without code.

Alternatives considered:
- A pydantic-settings field such as `LANGCHAIN_EMBEDDING_DEPLOYMENT_ID`: one value for all embeddings models, so it breaks when a second embeddings model is added, and it differs from the LLM pattern.
- Making the config `deployment` field a free string: the GPT-5 family rules, the index export check and every existing config depend on the logical name, so this is a larger and riskier change.

### D2: Env var prefix `EMBEDDING_MODELS_`
The LLM prefix is `LLM_MODELS_`, named after the enum. `EMBEDDING_MODELS_` follows the same rule for `EmbeddingModelsEnum`, so `TEXT_EMBEDDING_3_LARGE` gives `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE`.

### D3: One shared lookup, and an empty value counts as unset
A module-level helper returns the env var value when it is non-empty, and the logical name otherwise. Both enums call it. Today an empty `LLM_MODELS_*` value makes the backend call a deployment with an empty id, which fails on every request. Falling back to the logical name matches what an operator means when they blank the value, and keeps the two enums identical.

### D4: The env var is read each time a client is built
Like the LLM property, the embeddings property reads the environment on each access, with no cache. `EmbeddingModels` caches only the embedding length, keyed by the logical name, which does not change with the deployment because the deployment serves the same model.

### D5: README describes the pattern, not each model
The per-model `LLM_MODELS_*` rows in `statgpt/common/README.md` are stale: they list Gemini models that are gone, miss every GPT-5 model, and give defaults such as `gpt-4-1-2025-04-14` that are not the logical names. One row per prefix, which points at the enum for the list of `<MODEL>` names, cannot go stale when a model is added.

## Risks / Trade-offs

- [An env var points at a deployment of a different embeddings model] → Search compares vectors from two models and returns wrong matches, or fails if the vector length differs. The backend cannot detect this. The README row tells operators that the env var must name a deployment of the same model.
- [Pre-existing: `EmbeddingModels._AZURE_OPENAI_MODELS` lists `text-embedding-ada-002`, which `EmbeddingModelsEnum` does not] → A channel that names it fails with an enum error instead of "Unknown model name". This change does not touch it.
- [The env var is set on only one service] → The admin backend (indexing) and the chat backend (search) both build embeddings clients. If only one gets the env var, the other calls the old deployment and fails once DIAL removes it. The README row says to set it on both.

## Migration Plan

1. Deploy the backend with this change. Nothing changes while no `EMBEDDING_MODELS_*` env var is set.
2. Set `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE` (and the `LLM_MODELS_*` env vars for renamed LLMs) on the admin and chat services, through each service's `env` values in the Helm chart.

Rollback: unset the env var, or deploy the previous backend image. Indexes stay valid in both directions, because the model and its logical name do not change.
