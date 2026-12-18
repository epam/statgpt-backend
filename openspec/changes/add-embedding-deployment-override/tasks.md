## 1. Deployment id lookup

- [ ] 1.1 Add a helper in `statgpt/common/config/llm_models.py` that returns the env var value when it is non-empty and the logical name otherwise, and use it in `LLMModelsEnum.deployment_id`
- [ ] 1.2 Add `EmbeddingModelsEnum.deployment_id`, reading `EMBEDDING_MODELS_<NAME>` through the same helper
- [ ] 1.3 Pass `model_config.deployment.deployment_id` as `azure_deployment` in `get_embeddings_model` (`statgpt/common/utils/models.py`)

## 2. Tests

- [ ] 2.1 Unit tests for both enums: env var set, unset and empty
- [ ] 2.2 Unit tests that `get_chat_model` and `get_embeddings_model` build their client with the overriding deployment id, while the model config keeps the logical name

## 3. Docs

- [ ] 3.1 Replace the per-model `LLM_MODELS_*` rows in `statgpt/common/README.md` with one `LLM_MODELS_<MODEL>` row and add one `EMBEDDING_MODELS_<MODEL>` row: where to find `<MODEL>`, the fallback, that the deployment must serve the same model, and that the admin and chat services both need it

## 4. Verification

- [ ] 4.1 Run `make format`, `make lint` and `make test_unit`
- [ ] 4.2 Run `openspec validate add-embedding-deployment-override --strict`
