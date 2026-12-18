# Proposal

## Why

DIAL can rename a model deployment without changing the model behind it, for example `gpt-5.4-2026-03-05` to `azure.gpt-5.4`. Channel configs name models by a fixed logical name, and for LLMs the env var `LLM_MODELS_<MODEL>` maps that name to the actual DIAL deployment id. The embeddings model has no such env var: the backend always calls the DIAL deployment `text-embedding-3-large`, and a config cannot name another one. When DIAL renames the embeddings deployment, indexing and search stop working, and only a code change can fix it.

No spec describes the logical names and their mapping to DIAL deployment ids today, so the LLM mapping is also undocumented outside the README table.

## What Changes

- **Embeddings deployment override**: a new env var `EMBEDDING_MODELS_<MODEL>` per embeddings model sets the DIAL deployment id that the backend calls for that model, for example `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE=azure.text-embedding-3-large`. When the env var is not set or is empty, the backend calls the deployment named like the model, as it does now. An empty `LLM_MODELS_<MODEL>` gets the same fallback.
- **For embeddings, the logical name stays everywhere else**: channel configs (`llm_model`), `LANGCHAIN_EMBEDDING_DEFAULT_MODEL`, the embeddings model name stored with an exported index and checked on import, and the name recorded with the duration of an embeddings call keep the logical name. Existing configs, databases and index exports stay valid, and no reindexing is needed, because the override points at the same model under a new deployment id.
- **Spec for both model types**: a new capability states the rule for LLMs (as it works today) and for embeddings (new) in one place.
- **README**: the stale per-model `LLM_MODELS_*` rows in `statgpt/common/README.md` (some name models that no longer exist, some give wrong defaults) are replaced with one row for `LLM_MODELS_<MODEL>` and one row for `EMBEDDING_MODELS_<MODEL>`.

## Capabilities

### New Capabilities

- `model-deployments`: configs name LLMs and embeddings models by a fixed logical name, and an env var per model maps that name to the DIAL deployment id that the backend calls.

### Modified Capabilities

None.

## Impact

- Code: `EmbeddingModelsEnum` in `statgpt/common/config/llm_models.py` gets a `deployment_id` property like `LLMModelsEnum`, and `get_embeddings_model` in `statgpt/common/utils/models.py` calls it.
- Docs: the env var table in `statgpt/common/README.md`.
- Tests: new unit tests for the LLM and embeddings deployment ids.
- Deployment: the admin backend (indexing) and the chat backend (search) both create embeddings, so an environment that uses a renamed deployment sets the env var on both. The Helm chart already passes any env var through each service's `env` values, so the chart needs no change.
- No database migration, no config schema change, no API change.
