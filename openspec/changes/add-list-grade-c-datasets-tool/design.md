# Design

## Context

See proposal.md for the motivation and `specs/list-discovery-datasets-tool/spec.md` for the behavior. Current state that shapes the approach:

- Discovery records live in `discovery_datasets` with a generated, lower-cased `agency_key`. `DiscoveryDatasetService` (`statgpt/common/services/discovery_dataset.py`) already matches an agency through that key (`_filters(..., agency=...)`), and `get_published_counts_by_agency` defines "published" as indexing status `INDEXED` or `OUTDATED`, reporting one spelling per key with SQL `min(agency)`. The Available Datasets tool reaches it through `ChannelServiceFacade.get_discovery_dataset_counts`.
- A full record row is heavy: `indicators_coverage` and the two `indicators_summary_*calls` JSONB columns can outweigh the descriptive fields many times over.
- `DiscoveryDatasetBase.dataset_id` validates sheet-name rules on read. `DiscoveryDataset` relaxes the check because old rows can break it, so anything read back from the table must not reuse the strict type.
- Grade B datasets (#545) will share the discovery record, and a registry can hold thousands of dataflows.
- `SupremeAgentExecutor.stream_response` builds a fresh `ToolCaller` (and so fresh tool instances) for every response. Tool calls of one agent iteration run concurrently (`asyncio.gather`).
- Tools attach files to the response through `ChainParameters.get_choice(inputs).add_attachment(...)` after uploading with `attachments_storage_factory(auth_context.api_key)`. In the MCP flow the choice is a `NullChoice` that drops attachments, and `inputs` carries `InvocationSource.MCP`.
- `ChannelConfig.tools` feeds the agent's tool list (`agent_tools`), the MCP tool list and call resolution, and the out-of-scope checker. Tools without a dedicated MCP class are served by `LangChainMcpTool`, which returns the LangChain tool's text.
- `ChannelConfig` already rejects incompatible tool settings in a model validator (`_validate_mcp_app_resource_bindings`).

## Goals / Non-Goals

**Goals:**

- Read only the descriptive columns, and only the page the agent asks for; load an agency's full list only when its CSV is attached.
- Make the "one CSV per agency per response" rule hold under concurrent calls without new plumbing through the request pipeline.
- Keep MCP and agent responses identical apart from the CSV.

**Non-Goals:**

- Changing the Available Datasets tool, its metadata-only note or its counts.
- A dedicated MCP interface with structured content and an `outputSchema`.
- Localized CSV headers, filtering or searching within an agency's list, or listing indicators.
- Listing Grade B datasets: the type is named for them, but they are added when #545 lands.

## Decisions

### Grade-neutral type, per-channel agent-facing name

The type is `LIST_DISCOVERY_DATASETS` (channel field `list_discovery_datasets`): a code identifier, stable once channels configure it, named for discovery datasets of any grade. The agent-facing `name` and `description` are channel config and describe what the channel offers today (e.g. `List_Metadata_Only_Datasets`), so a channel renames them in config, without a code change, when Grade B joins.

- *Alternative*: `LIST_GRADE_C_DATASETS` or `LIST_METADATA_ONLY_DATASETS`. Both stop fitting once Grade B datasets, which can be queried on demand, are listed, and force another rename of a configured type.

### Page in SQL; load the full list only for the CSV

Three `DiscoveryDatasetService` queries, all filtered by `agency_key` and the published statuses:

1. `SELECT min(agency), count(*)`: a count of 0 means the agency is unknown. `min(agency)` is computed the way `get_published_counts_by_agency` computes it, so the CSV title uses the spelling the Available Datasets tool reports.
2. The page: the nine descriptive columns, `ORDER BY lower(name), dataset_id_key LIMIT page_size OFFSET (page - 1) * page_size`. `(channel, agency_key, dataset_id_key)` is unique, so the order is total within an agency.
3. The full list, same columns and order without `LIMIT`, run inside the CSV lock only when this response has not attached the agency's CSV yet and the call is not over MCP.

A typical call (a later page, or any MCP call) makes two small queries; the first chat call for an agency makes three.

- *Alternative*: load the whole list once per call and slice the page in memory (the original decision). MCP calls and later pages read and drop most of the list, which grows with Grade B registries.
- *Alternative*: `COUNT(*) OVER()` in the page query. A page beyond the last returns no rows, so it cannot tell a known agency from an unknown one, and the miss still needs a second query.

The rows are returned as a lightweight common schema (`DiscoveryDatasetListing`) with plain `str` fields, so reading never applies the strict `dataset_id` sheet-name check. The "published" status clause is a shared helper used by these queries and `get_published_counts_by_agency`, so the counts the Available Datasets tool reports and the lists this tool returns cannot disagree.

### Unknown agency reuses the published counts

On a count of 0, the tool calls the existing `get_discovery_dataset_counts()` and lists its keys (already one stored spelling per `agency_key`) sorted case-insensitively. This query only runs on a miss. The miss response is plain text, like `dataset_not_found_message` in the structure tool, and needs no JSON shape of its own.

### Per-response CSV dedupe lives on the tool instance

The tool keeps `_csv_locks: dict[str, asyncio.Lock]` and `_attached_csv_agencies: set[str]`, keyed by the folded agency (`normalize_key_part`). A call takes the agency's lock (`setdefault`, with no `await` between lookup and insert), skips the CSV if the agency is already in the set, and otherwise loads the full list, uploads, attaches and adds it. A concurrent call for the same agency waits on the lock and then sees the set. A failed load or upload leaves the set unchanged, so the next call retries.

Instance state is response-scoped because `ToolCaller.from_config` runs once per `stream_response`. A docstring on the fields records that dependency, and a unit test pins it.

- *Alternative*: the conversation `state` dict. It is persisted into the response and sent back on the next turn, which is the wrong scope and leaks bookkeeping into the client.
- *Alternative*: a new `ChainParametersConfig` key created in `channel_completion`. It works, but it is plumbing for a single tool.
- *Alternative*: an `asyncio.Task` per agency shared by concurrent callers. That also works, but retry-after-failure is harder to express than with a lock and a set.

### CSV built with pandas and uploaded with the user's key

The tool builds a `DataFrame` of the eight CSV columns (the descriptive fields without `dataset_id`) and uploads it with `AttachmentsStorage.put_csv_from_dataframe`, the same path and format as the Data Query CSVs. The file name is the agency with non-alphanumerics replaced by `_` and cut to 32 characters. `put_csv` adds a UUID, so names never collide. The title is `csv_attachment_title.replace("{agency}", agency)` with the spelling from the count query, not `str.format`, so stray braces in a configured title cannot raise. Load and upload errors are caught and logged. The page is still returned, without the `note`.

The CSV step is skipped entirely when `ChainParameters.get_invocation_source(inputs)` is `MCP`: the `NullChoice` would drop the attachment, so the load and upload would be wasted.

### Response model and result stage

The tool returns a Pydantic model serialized with `model_dump_json(exclude_none=True)`, with snake_case keys like the Availability tool's payload: `note` (only when the CSV is attached), `page`, `page_size`, `total_datasets`, `total_pages`, `datasets`. That JSON goes to the agent only. The result stage gets a markdown list built from the same page: a heading with the agency, the page position and the total, then one line per dataset with its name linked to its URL and its reference area, time and frequency coverage. The `note` is agent guidance and stays out of the stage. `page` is validated by the args schema (`Field(default=1, ge=1)`), so LangChain and the MCP argument validation both reject 0.

### Gate in `ChannelConfig.tools`

`ChannelConfig.tools` drops the `list_discovery_datasets` tool while `is_discovery_lookup_available` is false, the same way it drops disabled tools. That one place covers the agent, MCP listing, MCP call resolution and the out-of-scope checker.

- *Alternative*: a config validator that rejects the tool without an enabled discovery block. Too strict: admins toggle `discoveryDatasets.enabled` at runtime to index before showing records, and the config would become invalid.
- *Alternative*: let the tool answer "unavailable". The agent would still see the tool and waste iterations on it.

### Validator for the Available Datasets pairing

An `after` model validator on `ChannelConfig`, next to `_validate_mcp_app_resource_bindings`, rejects a config whose `list_discovery_datasets` is enabled unless `available_datasets` is set, enabled and has `details.include_metadata_only_datasets` true. The error names both tools and the flag. A disabled tool block is not checked, and the discovery lookup does not take part: the gate above handles it.

Unlike the lookup, `include_metadata_only_datasets` is not a staging switch: without it the agent has no list of agency names to pass, so the tool is misconfigured, and an error on save tells the admin instead of the agent wasting an iteration on the unknown-agency fallback. `ChannelConfig` is also validated when a channel loads; no stored config has the tool yet, so no channel stops loading.

- *Alternative*: only reword the description to let the agent guess and rely on the unknown-agency fallback. It costs an iteration on every such channel and hides the misconfiguration.
- *Alternative*: also gate the tool silently on the flag. It hides the misconfiguration from the admin.

## Risks / Trade-offs

- [The dedupe relies on tool instances being per response; a future refactor that caches `ToolCaller` would make the CSV attach once per process instead of once per response] → A unit test asserts that `ToolCaller.from_config` builds new tool instances on every call, and the fields' docstring states the assumption.
- [The count, the page and the CSV are separate queries, so a reindex between them can make the page and the CSV differ by a record] → Accepted: records change only on admin-triggered indexing, and the next response attaches a fresh CSV.
- [Turning off `include_metadata_only_datasets` now also requires disabling the tool] → Intended; the validation error names the tool to disable.
- [The agent may still page through everything despite the `note`] → A channel's tool description can tell it to fetch further pages only when the user needs them listed in the chat. The iteration cap (`max_agent_iterations`, default 5) bounds the damage.
- [Over MCP the text passthrough advertises no `outputSchema`] → Accepted for now (Non-Goals). The JSON text is self-describing.

## Migration Plan

- No database migration and no new environment variables.
- Deploy, then add a `list_discovery_datasets` block to the channels that should offer the tool and set `include_metadata_only_datasets: true` on their `available_datasets` tool.
- Rollback: remove or disable the tool block.

## Open Questions

- Should the Available Datasets tool's metadata-only note point the agent to this tool by name when both are configured? That would change `available-datasets-tool` and can follow separately once the new tool has been used in practice.
