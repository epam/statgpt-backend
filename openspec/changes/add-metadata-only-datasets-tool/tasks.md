# Tasks

## 1. Configuration

- [x] 1.1 Add `ToolTypes.METADATA_ONLY_DATASETS` (`statgpt/common/schemas/enums.py`), `MetadataOnlyDatasetsDetails(BaseToolDetails)` with `page_size: PositiveInt = 25` and `csv_attachment_title: str = "{agency} datasets"` (`tool_details.py`), and `MetadataOnlyDatasetsTool(BaseToolConfig)` (`tools.py`), exported from `statgpt.common.schemas`; verify a unit test parses a minimal tool block and gets both defaults
- [x] 1.2 Add `ChannelConfig.metadata_only_datasets`, list it in `tool_fields`, and make `ChannelConfig.tools` drop it while `is_discovery_lookup_available` is false; verify unit tests in `tests/unit/common/schemas/` show the tool in `tools` and `agent_tools` with an enabled discovery block, and absent from both when the block is missing or `enabled: false`
- [x] 1.3 Change the default of `SupremeAgentConfig.max_agent_iterations` from 5 to 7 and update its field description; verify a unit test that a config without the key gets 7 and one with `5` keeps 5

## 2. Data access

- [ ] 2.1 Add a lightweight common schema for a published record's nine descriptive fields (plain `str`, no sheet-name validation on `dataset_id`) and `DiscoveryDatasetService.get_published_by_agency(channel_id, agency)` selecting only those columns, filtered by `agency_key` and the published statuses, ordered by `lower(name)`, then `dataset_id_key`. Move the published-status clause into a helper shared with `get_published_counts_by_agency`. Verify an integration test in `tests/integration/services/` covers the case- and whitespace-insensitive agency match, the exclusion of `NEW`/`FAILED` records and of other channels, and the ordering (`make test_integration`)
- [x] 2.2 Expose it as `ChannelServiceFacade.get_published_discovery_datasets(agency)` (`statgpt/app/services/chat_facade.py`), opening a read-only session like `get_discovery_dataset_counts`; verify the existing facade unit tests still pass and a unit test asserts the delegation with the channel id

## 3. Agent tool

- [x] 3.1 Create `statgpt/app/chains/datasets_meta/metadata_only_datasets_tool.py` with `MetadataOnlyDatasetsArgs(ToolArgs)` (`agency: str`, `page: int = Field(default=1, ge=1)`), the response model (`note`, `page`, `page_size`, `total_datasets`, `total_pages`, `datasets`) and the tool class registered for `METADATA_ONLY_DATASETS`, importing it in `statgpt/app/chains/__init__.py`. It returns the page as JSON (`exclude_none`) and appends it to the result stage. Verify unit tests with a mocked facade cover the page slice, `total_pages` rounding up, a page beyond the last (empty `datasets`, same totals), the default page size, the exact set of dataset keys, and `page=0` being rejected by the args schema
- [x] 3.2 Implement the unknown-agency response: on an empty result, list the keys of `get_discovery_dataset_counts()` sorted case-insensitively, with no CSV. Verify unit tests cover a miss with agencies present and a channel with no published records
- [x] 3.3 Implement the CSV attachment: build the eight-column `DataFrame` (no `dataset_id`) from the full list, upload it with `put_csv_from_dataframe` under a sanitized file name, attach it to the choice titled by `csv_attachment_title` (`str.replace` of `{agency}`), and add the `note` while the CSV is attached. Skip all of it when the invocation source is `MCP`. Verify unit tests with a mocked attachments storage cover the 60-row CSV on page 1, the column list, the title, the `note`, and no upload or `note` in an MCP call
- [x] 3.4 Implement the per-response dedupe (`asyncio.Lock` per folded agency plus an attached set on the tool instance, documented as response-scoped) and the failure path (log, no `note`, retry on the next call). Verify unit tests cover pages 1 and 2 in sequence (one attachment), pages 1 and 2 via `asyncio.gather` (one attachment), two agencies (two attachments), two spellings of one agency (one attachment), an upload failure followed by a successful retry, and that `ToolCaller.from_config` returns new tool instances on each call

## 4. MCP

- [x] 4.1 Verify, with a unit test next to `tests/unit/app/mcp/`, that the tool is listed over MCP through `LangChainMcpTool` when the discovery lookup is available, that its advertised input schema has `agency` and `page` without `inputs`, and that a call returns the page JSON as one text block
- [x] 4.2 Leave the tool out of the sample channel config, since channels enable it in their own configuration; verify `tests/unit/cli/commands/test_sample_config_validates.py` still passes

## 5. Integration checks

- [x] 5.1 Run `make format` and `make lint`; verify both pass
- [ ] 5.2 Run `make test_unit` and `make test_integration`; verify both pass
- [x] 5.3 Run `openspec validate add-metadata-only-datasets-tool --strict`; verify the change is valid

## Workflow follow-up

- Mention the `max_agent_iterations` default change in the PR description, since it affects every channel that relies on the default.
- Archive the change after the PR is merged, which creates `openspec/specs/metadata-only-datasets-tool/spec.md`.
