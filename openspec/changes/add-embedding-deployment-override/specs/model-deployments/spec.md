## Purpose

Defines how configs name LLMs and embeddings models, and how an environment maps each model to the DIAL deployment that the backend calls, so that a renamed DIAL deployment needs an env var and no config or code change.

## ADDED Requirements

### Requirement: Configs name models by a logical name
Every model that a config names SHALL be named by a logical name from the backend's list of supported models, such as `gpt-5.4-2026-03-05` or `text-embedding-3-large`. This applies to LLM model configs in channel and tool configs, to the channel's embeddings model (`llm_model`), and to the defaults `LANGCHAIN_DEFAULT_MODEL` and `LANGCHAIN_EMBEDDING_DEFAULT_MODEL`. A DIAL deployment id that is not a logical name, such as `azure.gpt-5.4`, SHALL be rejected as a model name. This requirement covers models only: config fields that name a DIAL application, such as the Deep Research or web search deployment, take a DIAL deployment id directly.

#### Scenario: LLM config names a DIAL deployment id
- **WHEN** a channel config sets an LLM model config with `deployment: azure.gpt-5.4`
- **THEN** the config fails validation with an error that lists the supported logical names

#### Scenario: Channel names an unknown embeddings model
- **WHEN** a channel's `llm_model` is `azure.text-embedding-3-large` and the backend indexes or searches that channel's datasets
- **THEN** the operation fails with an error that names the unknown model

### Requirement: An env var per model sets the DIAL deployment id
Each supported model SHALL have its own env var that sets the DIAL deployment id the backend calls for that model: `LLM_MODELS_<MODEL>` for an LLM and `EMBEDDING_MODELS_<MODEL>` for an embeddings model. `<MODEL>` is the model's constant name in the backend's list of supported models, for example `LLM_MODELS_GPT_5_4_2026_03_05` for `gpt-5.4-2026-03-05` and `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE` for `text-embedding-3-large`. When the env var is not set or is empty, the backend SHALL call the DIAL deployment whose id equals the logical name.

#### Scenario: LLM deployment renamed
- **WHEN** a channel config names `gpt-5.4-2026-03-05` and `LLM_MODELS_GPT_5_4_2026_03_05=azure.gpt-5.4` is set
- **THEN** the backend sends that model's chat completion requests to the DIAL deployment `azure.gpt-5.4`

#### Scenario: Embeddings deployment renamed
- **WHEN** a channel's `llm_model` is `text-embedding-3-large` and `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE=azure.text-embedding-3-large` is set
- **THEN** the backend sends that channel's embeddings requests, for indexing and for search, to the DIAL deployment `azure.text-embedding-3-large`

#### Scenario: No env var set
- **WHEN** a channel's `llm_model` is `text-embedding-3-large` and `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE` is not set
- **THEN** the backend sends that channel's embeddings requests to the DIAL deployment `text-embedding-3-large`

#### Scenario: Empty env var
- **WHEN** `LLM_MODELS_GPT_5_4_2026_03_05` is set to an empty string and a config names `gpt-5.4-2026-03-05`
- **THEN** the backend sends that model's requests to the DIAL deployment `gpt-5.4-2026-03-05`

### Requirement: The model keeps its logical name
Setting a model's deployment env var SHALL NOT change how the backend identifies the model. These SHALL keep the logical name: config validation, the rules that depend on the model family (such as the GPT-5 parameter rules), and the embeddings model name stored with an exported index and compared when an index is imported. An LLM call SHALL record the called DIAL deployment id as the deployment of its token usage and of its call duration, and SHALL be priced by that deployment id, because DIAL prices a deployment by its id.

#### Scenario: Pricing of a renamed LLM deployment
- **WHEN** `LLM_MODELS_GPT_5_4_2026_03_05=azure.gpt-5.4` is set and a call to `gpt-5.4-2026-03-05` finishes
- **THEN** the token usage of that call names the deployment `azure.gpt-5.4`, and its price comes from the DIAL pricing of `azure.gpt-5.4`

#### Scenario: Index export from before the rename
- **WHEN** an index was exported while `EMBEDDING_MODELS_TEXT_EMBEDDING_3_LARGE` was not set, and it is imported into the same channel after the env var is set to `azure.text-embedding-3-large`
- **THEN** the import passes the embeddings model check, because both sides name the model `text-embedding-3-large`

#### Scenario: GPT-5 rules apply to a renamed deployment
- **WHEN** `LLM_MODELS_GPT_5_4_2026_03_05=azure.gpt-5.4` is set and an LLM model config names `gpt-5.4-2026-03-05` without `reasoning_effort`
- **THEN** the config fails validation, because `reasoning_effort` is required for GPT-5 models
