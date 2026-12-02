# Proposal

## Why

Issue #853. When a user asks "which datasets does agency X have?", the agent can only answer with a number for the agency's metadata-only (Grade C, discovery) datasets. The Available Datasets tool counts them per agency without listing them, and the discovery lookup returns only the datasets that match a data query. No tool lets the agent list an agency's metadata-only datasets.

## What Changes

- **New tool `METADATA_ONLY_DATASETS`**, configured under a new `metadata_only_datasets` channel config field. It takes an `agency` and a 1-based `page` and returns, as JSON, one page of the channel's published discovery records of that agency: the records the discovery index holds, so the same datasets the Available Datasets tool counts.
- **Page size**: 25 datasets per page by default, overridable with `details.page_size`.
- **Dataset fields**: each dataset carries its descriptive fields (agency, dataset ID, name, description, URL, reference area, regional coverage, time coverage, frequency coverage). The tool leaves out the record's system fields (database ID, channel, validation and indexing state, timestamps, derived indicator summary) and its indicator list (`indicators_coverage`).
- **Pagination info**: the response carries the page number, page size, total datasets and total pages, so the agent can tell whether to fetch the next page.
- **Unknown agency**: when the agency has no published records, the response says so and lists the agencies that have them, so the agent can retry with a name the tool matches.
- **CSV attachment**: in the chat flow, the tool attaches to the response a CSV with all of the agency's published records, not only the current page. The CSV has the descriptive fields without the dataset ID, and it is not added to the agent's context. Within one response the CSV for an agency is attached once, however many times the tool is called for that agency. When the CSV is attached, the response tells the agent so, and the agent can point the user to it instead of paging through the whole list.
- **Availability**: the tool is offered only while the channel's discovery lookup is available (`discovery_datasets` configured and enabled), the same gate the Available Datasets tool uses to count these datasets.
- **MCP**: the tool is served over MCP by the existing text passthrough, with the same JSON and no CSV, since an MCP call has no chat response to attach to.
- **Agent iterations**: the default `supreme_agent.max_agent_iterations` goes from 5 to 7, so the agent can page through the list and still have iterations left to answer. Channels that set the value explicitly keep it.

## Capabilities

### New Capabilities

- `metadata-only-datasets-tool`: lists one agency's metadata-only (Grade C) datasets page by page, attaches the full list as a CSV in the chat flow, and sets the agent iteration default that lets the agent page through it.

### Modified Capabilities

None. The Available Datasets tool still counts metadata-only datasets without listing them, and MCP exposure follows the existing rules for tools without a dedicated MCP interface.

## Impact

- Config schemas: a new `ToolTypes.METADATA_ONLY_DATASETS`, a `MetadataOnlyDatasetsTool` config with `MetadataOnlyDatasetsDetails` (`page_size`, `csv_attachment_title`), a new `ChannelConfig.metadata_only_datasets` field added to `tool_fields`, and a changed default of `SupremeAgentConfig.max_agent_iterations` (`statgpt/common/schemas/`).
- Data access: a new `DiscoveryDatasetService` query for an agency's published records (`statgpt/common/services/discovery_dataset.py`), exposed through `ChannelServiceFacade` (`statgpt/app/services/chat_facade.py`).
- Chat backend: a new LangChain tool in `statgpt/app/chains/datasets_meta/`, imported where the tool registry is populated.
- Sample config: unchanged. Channels enable the tool in their own configuration.
- No database migration, no admin API change. The admin frontend edits channel configs as JSON, so it needs no change. Helm is unaffected (no new environment variables).
