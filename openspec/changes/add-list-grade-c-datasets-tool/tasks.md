# Tasks

## 1. Configuration

- [ ] 1.1 Add `ToolTypes.LIST_DISCOVERY_DATASETS` (`statgpt/common/schemas/enums.py`), `ListDiscoveryDatasetsDetails(BaseToolDetails)` with `page_size: PositiveInt = 25` and `csv_attachment_title: str = "{agency} datasets"` (`tool_details.py`), and `ListDiscoveryDatasetsTool(BaseToolConfig)` (`tools.py`), exported from `statgpt.common.schemas`, replacing the `LIST_GRADE_C_DATASETS` / `ListGradeCDatasets*` names; verify a unit test parses a minimal tool block and gets both defaults
- [ ] 1.2 Add `ChannelConfig.list_discovery_datasets` (replacing `list_grade_c_datasets`), list it in `tool_fields`, and make `ChannelConfig.tools` drop it while `is_discovery_lookup_available` is false; verify unit tests in `tests/unit/common/schemas/` show the tool in `tools` and `agent_tools` with an enabled discovery block, and absent from both when the block is missing or `enabled: false`
- [ ] 1.3 Restore the default of `SupremeAgentConfig.max_agent_iterations` to 5 and drop the sentence added to its field description; remove the unit test of the 7 default
- [ ] 1.4 Add a `ChannelConfig` `after` validator rejecting an enabled `list_discovery_datasets` unless `available_datasets` is set, enabled and has `details.include_metadata_only_datasets` true, with an error naming both tools and the flag; verify unit tests cover the valid pairing, the flag off, `available_datasets` missing and disabled, the tool disabled (accepted), and the lookup disabled (accepted, tool left out)

## 2. Data access

- [ ] 2.1 Keep the lightweight `DiscoveryDatasetListing` schema and the shared published-status helper, and replace `get_published_by_agency` with three `DiscoveryDatasetService` queries filtered by `agency_key` and the published statuses: the agency's `min(agency)` and count, one page of the nine descriptive columns ordered by `lower(name)`, then `dataset_id_key` with `LIMIT`/`OFFSET`, and the full list in the same order. Verify an integration test in `tests/integration/services/` covers the case- and whitespace-insensitive agency match, the exclusion of `NEW`/`FAILED` records and of other channels, the ordering, page boundaries and a page beyond the last, a count of 0 for an unknown agency, and the spelling matching `get_published_counts_by_agency` (`make test_integration`)
- [ ] 2.2 Expose them through `ChannelServiceFacade` (`statgpt/app/services/chat_facade.py`), each opening a read-only session like `get_discovery_dataset_counts`; verify unit tests assert the delegation with the channel id

## 3. Agent tool

- [ ] 3.1 Rename the module to `statgpt/app/chains/datasets_meta/list_discovery_datasets_tool.py` and its classes to `ListDiscoveryDatasets*`, registered for `LIST_DISCOVERY_DATASETS` and imported in `statgpt/app/chains/__init__.py`. Build the response from the count and page queries, return it as JSON (`exclude_none`) to the agent, and render the result stage as a markdown list (heading with agency, page position and total; each dataset's name linked to its URL with reference area, time and frequency coverage), without the JSON or the `note`. Verify unit tests with a mocked facade cover the page request (offset and limit), `total_pages` rounding up, a page beyond the last (empty `datasets`, same totals), the default page size, the exact set of dataset keys, `page=0` being rejected by the args schema, and a stage with linked names and no JSON or `note`
- [x] 3.2 Implement the unknown-agency response: on an empty result, list the keys of `get_discovery_dataset_counts()` sorted case-insensitively, with no CSV. Verify unit tests cover a miss with agencies present and a channel with no published records. Triggered by a count of 0 after task 3.1
- [ ] 3.3 Load the full list only inside the CSV lock when the agency's CSV is not attached yet and the call is not over MCP, and title the CSV with the spelling from the count query. Build the eight-column `DataFrame` (no `dataset_id`), upload it with `put_csv_from_dataframe` under a sanitized file name, attach it to the choice titled by `csv_attachment_title` (`str.replace` of `{agency}`), and add the `note` while the CSV is attached. Verify unit tests with a mocked attachments storage cover the 60-row CSV on page 1, the column list, the title, the `note`, no full-list query on page 2 of the same response, and no full-list query, upload or `note` in an MCP call
- [x] 3.4 Implement the per-response dedupe (`asyncio.Lock` per folded agency plus an attached set on the tool instance, documented as response-scoped) and the failure path (log, no `note`, retry on the next call). Verify unit tests cover pages 1 and 2 in sequence (one attachment), pages 1 and 2 via `asyncio.gather` (one attachment), two agencies (two attachments), two spellings of one agency (one attachment), an upload failure followed by a successful retry, and that `ToolCaller.from_config` returns new tool instances on each call

## 4. MCP and sample config

- [ ] 4.1 Update the MCP unit test next to `tests/unit/app/mcp/` for the new names; verify the tool is listed over MCP through `LangChainMcpTool` when the discovery lookup is available, that its advertised input schema has `agency` and `page` without `inputs`, and that a call returns the page JSON as one text block
- [ ] 4.2 Add a `list_discovery_datasets` block to `configurations/clients/sample/tools.yaml` after `discovery_datasets` (name `List_Metadata_Only_Datasets`, a description saying that `Query_Data` cannot return these datasets' values but shows the user links to the relevant ones, and a comment that it is offered only while the lookup is enabled), set `include_metadata_only_datasets: true` on the sample `available_datasets`, and check the sample channels and README for tool lists; verify `tests/unit/cli/commands/test_sample_config_validates.py` passes

## 5. Integration checks

- [ ] 5.1 Run `make format` and `make lint`; verify both pass
- [ ] 5.2 Run `make test_unit` and `make test_integration`; verify both pass
- [ ] 5.3 Run `openspec validate add-list-grade-c-datasets-tool --strict`; verify the change is valid

## Workflow follow-up

- Update the channel config MR: type `list_discovery_datasets`, `name: List_Metadata_Only_Datasets`, the `Query_Data` wording in the description, and `include_metadata_only_datasets: true` on `available_datasets`.
- Reply to the PR review comments with the resolutions.
- Archive the change after the PR is merged, which creates `openspec/specs/list-discovery-datasets-tool/spec.md`.
