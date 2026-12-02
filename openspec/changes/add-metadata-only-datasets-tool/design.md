# Design

## Context

See proposal.md for the motivation and `specs/metadata-only-datasets-tool/spec.md` for the behavior. Current state that shapes the approach:

- Discovery records live in `discovery_datasets` with a generated, lower-cased `agency_key`. `DiscoveryDatasetService` (`statgpt/common/services/discovery_dataset.py`) already matches an agency through that key (`_filters(..., agency=...)`), and `get_published_counts_by_agency` defines "published" as indexing status `INDEXED` or `OUTDATED`. The Available Datasets tool reaches it through `ChannelServiceFacade.get_discovery_dataset_counts`.
- A full record row is heavy: `indicators_coverage` and the two `indicators_summary_*calls` JSONB columns can outweigh the descriptive fields many times over.
- `DiscoveryDatasetBase.dataset_id` validates sheet-name rules on read. `DiscoveryDataset` relaxes the check because old rows can break it, so anything read back from the table must not reuse the strict type.
- `SupremeAgentExecutor.stream_response` builds a fresh `ToolCaller` (and so fresh tool instances) for every response. Tool calls of one agent iteration run concurrently (`asyncio.gather`).
- Tools attach files to the response through `ChainParameters.get_choice(inputs).add_attachment(...)` after uploading with `attachments_storage_factory(auth_context.api_key)`. In the MCP flow the choice is a `NullChoice` that drops attachments, and `inputs` carries `InvocationSource.MCP`.
- `ChannelConfig.tools` feeds the agent's tool list (`agent_tools`), the MCP tool list and call resolution, and the out-of-scope checker. Tools without a dedicated MCP class are served by `LangChainMcpTool`, which returns the LangChain tool's text.

## Goals / Non-Goals

**Goals:**

- Read only the descriptive columns, in one query per call, ordered in the database.
- Make the "one CSV per agency per response" rule hold under concurrent calls without new plumbing through the request pipeline.
- Keep MCP and agent responses identical apart from the CSV.

**Non-Goals:**

- Changing the Available Datasets tool, its metadata-only note or its counts.
- A dedicated MCP interface with structured content and an `outputSchema`.
- Localized CSV headers, filtering or searching within an agency's list, or listing indicators.

## Decisions

### Load the agency's whole list once per call and slice the page in memory

A new `DiscoveryDatasetService.get_published_by_agency(channel_id, agency)` selects only the nine descriptive columns of the agency's published records, ordered by `lower(name)`, then `dataset_id_key`. The page, the totals and the CSV all come from that one result. `(channel, agency_key, dataset_id_key)` is unique, so the order is total within an agency.

- *Alternative*: SQL `COUNT` plus `LIMIT/OFFSET` for the page, and a third unpaged query for the CSV. That means three round trips, and the CSV and the page could come from different snapshots. An agency has tens to a few hundred records, and the narrow projection keeps the full list cheap.

The rows are returned as a new lightweight common schema (e.g. `DiscoveryDatasetListing`) with plain `str` fields, so reading never applies the strict `dataset_id` sheet-name check. The "published" status clause moves into a shared helper used by both this query and `get_published_counts_by_agency`, so the counts the Available Datasets tool reports and the lists this tool returns cannot disagree.

### Unknown agency reuses the published counts

On an empty result, the tool calls the existing `get_discovery_dataset_counts()` and lists its keys (already one stored spelling per `agency_key`) sorted case-insensitively. This second query only runs on a miss. The miss response is plain text, like `dataset_not_found_message` in the structure tool, and needs no JSON shape of its own.

### Per-response CSV dedupe lives on the tool instance

The tool keeps `_csv_locks: dict[str, asyncio.Lock]` and `_attached_csv_agencies: set[str]`, keyed by the folded agency (`normalize_key_part`). A call takes the agency's lock (`setdefault`, with no `await` between lookup and insert), skips the upload if the agency is already in the set, and otherwise uploads, attaches and adds it. A concurrent call for the same agency waits on the lock and then sees the set. A failed upload leaves the set unchanged, so the next call retries.

Instance state is response-scoped because `ToolCaller.from_config` runs once per `stream_response`. A docstring on the fields records that dependency, and a unit test pins it.

- *Alternative*: the conversation `state` dict. It is persisted into the response and sent back on the next turn, which is the wrong scope and leaks bookkeeping into the client.
- *Alternative*: a new `ChainParametersConfig` key created in `channel_completion`. It works, but it is plumbing for a single tool.
- *Alternative*: an `asyncio.Task` per agency shared by concurrent callers. That also works, but retry-after-failure is harder to express than with a lock and a set.

### CSV built with pandas and uploaded with the user's key

The tool builds a `DataFrame` of the eight CSV columns (the descriptive fields without `dataset_id`) and uploads it with `AttachmentsStorage.put_csv_from_dataframe`, the same path and format as the Data Query CSVs. The file name is the agency with non-alphanumerics replaced by `_` and cut to 32 characters. `put_csv` adds a UUID, so names never collide. The title is `csv_attachment_title.replace("{agency}", agency)`, not `str.format`, so stray braces in a configured title cannot raise. Upload errors are caught and logged. The page is still returned, without the `note`.

The CSV step is skipped entirely when `ChainParameters.get_invocation_source(inputs)` is `MCP`: the `NullChoice` would drop the attachment, so the upload would be wasted.

### Response model

The tool returns a Pydantic model serialized with `model_dump_json(exclude_none=True)`, with snake_case keys like the Availability tool's payload: `note` (only when the CSV is attached), `page`, `page_size`, `total_datasets`, `total_pages`, `datasets`. The same JSON is appended to the tool's result stage in a ```json block. `page` is validated by the args schema (`Field(default=1, ge=1)`), so LangChain and the MCP argument validation both reject 0.

### Gate in `ChannelConfig.tools`

`ChannelConfig.tools` drops the `metadata_only_datasets` tool while `is_discovery_lookup_available` is false, the same way it drops disabled tools. That one place covers the agent, MCP listing, MCP call resolution and the out-of-scope checker.

- *Alternative*: a config validator that rejects the tool without an enabled discovery block. Too strict: admins toggle `discoveryDatasets.enabled` at runtime, and the config would become invalid.
- *Alternative*: let the tool answer "unavailable". The agent would still see the tool and waste iterations on it.

### Iteration default

`SupremeAgentConfig.max_agent_iterations` changes its default from 5 to 7. The tool itself does not cap paging: the iteration budget does, and the CSV `note` gives the agent a reason to stop paging early.

## Risks / Trade-offs

- [Raising the default iterations raises worst-case latency and token cost for every channel that relies on the default, whether or not it uses the new tool] → Channels can pin `max_agent_iterations: 5`. The PR description calls out the change.
- [The dedupe relies on tool instances being per response; a future refactor that caches `ToolCaller` would make the CSV attach once per process instead of once per response] → A unit test asserts that `ToolCaller.from_config` builds new tool instances on every call, and the fields' docstring states the assumption.
- [An agency with thousands of records makes the per-call load and the CSV large] → The narrow projection keeps rows small, and the load is one indexed query on `channel_id`. Revisit with SQL paging if an agency's list grows into the thousands.
- [The agent may still page through everything despite the `note`] → A channel's tool description can tell it to fetch further pages only when the user needs them listed in the chat. The iteration cap bounds the damage.
- [Over MCP the text passthrough advertises no `outputSchema`] → Accepted for now (Non-Goals). The JSON text is self-describing.

## Migration Plan

- No database migration and no new environment variables.
- Deploy, then add a `metadata_only_datasets` block to the channels that should offer the tool. Channels without the block are unaffected apart from the iteration default.
- Rollback: remove or disable the tool block. To restore the old iteration budget, set `max_agent_iterations: 5`.

## Open Questions

- Should the Available Datasets tool's metadata-only note point the agent to this tool by name when both are configured? That would change `available-datasets-tool` and can follow separately once the new tool has been used in practice.
