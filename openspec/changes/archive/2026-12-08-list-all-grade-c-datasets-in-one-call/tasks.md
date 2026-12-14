# Tasks

## 1. Data access

- [x] 1.1 Remove the `offset` and `limit` parameters from `DiscoveryDatasetService.get_published_by_agency` (`statgpt/common/services/discovery_dataset.py`), keeping the published filter, the selected columns and the `lower(name)`, `dataset_id_key` order, and update its docstring. Drop the paging cases from `tests/integration/services/test_discovery_published_listing.py` and keep the agency match, status, channel and ordering cases; verify with `make test_integration`
- [x] 1.2 Remove the same parameters from `ChannelServiceFacade.get_published_discovery_datasets` (`statgpt/app/services/chat_facade.py`); verify `tests/unit/app/services/test_chat_facade_discovery_listing.py` asserts the delegation with the channel id and agency only

## 2. Configuration

- [x] 2.1 Remove `page_size` and `csv_attachment_title` from `ListDiscoveryDatasetsDetails` (`statgpt/common/schemas/tool_details.py`), leaving the class without fields of its own; verify `tests/unit/common/schemas/test_list_discovery_datasets_config.py` drops the default and override tests and gains one showing a block with stale `pageSize` and `csvAttachmentTitle` keys still parses

## 3. Agent tool

- [x] 3.1 In `statgpt/app/chains/datasets_meta/list_discovery_datasets_tool.py`, remove `page` from `ListDiscoveryDatasetsArgs`, replace `ListDiscoveryDatasetsPage` with a response model of `total_datasets` and `datasets`, and have `_arun` read the agency total, then the whole list, and return the JSON. Verify unit tests in `tests/unit/app/chains/test_list_discovery_datasets_tool.py` cover a 60-record agency listed in one call with `total_datasets` = 60, no `page`, `page_size`, `total_pages` or `note` keys, the exact set of dataset keys, the args schema without `page`, and a stale `page` (including 0) being ignored
- [x] 3.2 Delete the CSV path (`_ensure_csv_attached`, `_attach_csv`, `_csv_file_name`, `CSV_COLUMNS`, `CSV_ATTACHED_NOTE`, the locks, the attached set, `__init__`, and the imports only they use) and update the module docstring. Verify the CSV, title, note, dedupe, concurrency, retry and new-instance tests are replaced by one test that a chat call for two agencies uploads and attaches nothing
- [x] 3.3 Change `stage_content` to a heading with the agency and its total and no page position, followed by every dataset, and drop the empty-page branch; verify a unit test lists 60 linked names under a heading without "page" and without the JSON response, and the unknown-agency tests still pass unchanged

## 4. MCP and sample config

- [x] 4.1 Update `tests/unit/app/mcp/tools/test_list_discovery_datasets.py`: the advertised input schema has `agency` and no `page`, a call returns all 30 records as one text block without a `note` and uploads nothing, and the listing is awaited with the agency only; replace the page-below-one rejection test with one showing `page` = 0 is ignored. Verify the file passes
- [x] 4.2 In `configurations/clients/sample/tools.yaml`, remove `pageSize` and `csvAttachmentTitle` from the `list_discovery_datasets` details (drop `details` if empty) and the comment about the MCP description leaving the CSV out, and rewrite `description` and `mcpDescription` to say the tool returns all of the agency's datasets with their total, without pages or a CSV; verify `tests/unit/cli/commands/test_sample_config_validates.py` passes

## 5. Integration checks

- [x] 5.1 Run `grep -rn -i -E "page_size|pageSize|csv|page" statgpt/app/chains/datasets_meta/list_discovery_datasets_tool.py statgpt/common/schemas/tool_details.py` and the tool's tests; verify nothing of the removed pagination or CSV remains for this tool
- [x] 5.2 Run `make format` and `make lint`; verify both pass
- [x] 5.3 Run `make test_unit` and `make test_integration`; verify both pass
- [x] 5.4 Run `openspec validate list-all-grade-c-datasets-in-one-call --strict`; verify the change is valid

## Workflow follow-up

- In the PR, note that deployed channels enabling `list_discovery_datasets` must update the tool's `description` and `mcpDescription`, which still mention pages and a CSV.
- On archive, update the Purpose of `openspec/specs/list-discovery-datasets-tool/spec.md`: it still says the tool lists page by page and attaches a CSV.
- Archive the change after the PR is merged.
