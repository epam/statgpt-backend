# Proposal

## Why

The List Discovery Datasets tool (#853) gives the agent one page of an agency's metadata-only (Grade C) datasets at a time and attaches the agency's whole list to the response as a CSV. To show the full list in the chat, the agent has to call the tool once per page. Each call takes one of the agent's tool-calling iterations (`max_agent_iterations`, 5 by default), so for a large agency the agent can run out of iterations before it answers, and every page adds a round trip. The CSV repeats the list the user can read in the chat and adds a file to every response that uses the tool. Issue #861 asks for the whole list in one tool call and no CSV.

## What Changes

- **One call, whole list:** the tool returns all of the agency's published metadata-only datasets in one call, in the same order as today.
- **BREAKING (tool arguments):** the `page` argument is removed from the tool schema; the agent and MCP clients pass only `agency`. Tool arguments ignore unknown keys, so a client that still sends `page` gets the whole list instead of an error.
- **Response:** the JSON response keeps `total_datasets` and `datasets` and drops `page`, `page_size`, `total_pages` and the CSV `note`.
- **No CSV attachment:** the tool no longer builds, uploads or attaches a CSV, and no longer needs response-scoped state to attach it once per agency.
- **Config:** the `page_size` and `csv_attachment_title` tool details are removed. Tool details ignore unknown keys, so channel configs that still set `pageSize` or `csvAttachmentTitle` keep loading.
- **Result stage:** the stage lists all of the agency's datasets under a heading with the agency and its total, without the page position.
- **Unchanged:** agency matching, publishing filter, ordering, dataset fields, the unknown-agency message, the discovery lookup gate and the config check that pairs the tool with the Available Datasets tool.
- **Sample config:** the tool descriptions in `configurations/clients/sample/tools.yaml` no longer mention pages or a CSV.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `list-discovery-datasets-tool`: the tool lists the agency's whole list in one call. The page argument, page size, pagination info, CSV attachment, CSV title, once-per-response CSV rule, CSV note and CSV failure handling are removed; the stage, MCP result, ordering and unknown-agency requirements no longer refer to pages or the CSV.

## Impact

- Code: `statgpt/app/chains/datasets_meta/list_discovery_datasets_tool.py`; `ListDiscoveryDatasetsDetails` in `statgpt/common/schemas/tool_details.py` (and its use in `statgpt/common/schemas/tools.py`); the `offset`/`limit` parameters of `get_published_discovery_datasets` in `statgpt/app/services/chat_facade.py` and `get_published_by_agency` in `statgpt/common/services/discovery_dataset.py`, which have no other callers.
- Config: `configurations/clients/sample/tools.yaml`. Deployed channels should update the tool's `description` and `mcpDescription`, which today tell the agent about pages and the CSV.
- Tests: the unit tests of the tool, its MCP wrapper, the chat facade listing and the config, and the integration test of the published listing.
- Agent context: an agency with many datasets now puts its whole list, descriptions included, into one tool response. Accepted by #861; see the risk in design.
- Frontends: the CSV attachment no longer appears in chat responses. No API, migration or environment variable changes.
