# Design

## Context

See proposal.md - Why. Today `ListDiscoveryDatasetsTool._arun` (`statgpt/app/chains/datasets_meta/list_discovery_datasets_tool.py`):

1. Reads the agency's total and stored spelling with `get_published_discovery_agency_total`; `None` gives the unknown-agency message.
2. Reads one page with `get_published_discovery_datasets(agency, offset=..., limit=page_size)`.
3. In the chat flow, reads the whole list again and uploads it as a CSV, at most once per agency per response. It uses per-instance locks and a set of attached agencies for this, plus pandas and the attachments storage.
4. Returns `ListDiscoveryDatasetsPage` (JSON) to the agent and writes a page list with a "page N of M" heading to the stage.

The MCP wrapper calls the same `_arun` with the MCP invocation source, which already skips the CSV. Tool arguments and tool details are pydantic models that ignore unknown keys (`BaseYamlModel` sets `extra="ignore"`; `ToolArgs` uses pydantic's default), so removed fields do not break callers or configs that still send them.

## Goals / Non-Goals

**Goals:**
- One call returns the whole list; no attachment code path remains.
- Remove what pagination and the CSV needed, down to the data access layer, instead of leaving unused options.

**Non-Goals:**
- No cap or truncation of the list. #861 asks for the whole list; see Risks.
- No change to the Available Datasets tool, the discovery lookup, the agency matching or the dataset fields.
- No change to `max_agent_iterations`.

## Decisions

**Keep the agency-total query.** `_arun` still calls `get_published_discovery_agency_total` first. It tells an unknown agency apart from a known one and gives the stored spelling for the stage heading. `total_datasets` could be `len(datasets)` instead, but the total query is cheap and keeps the unknown-agency path from loading anything. Alternative: derive everything from the full list and drop the total query. Rejected because the stored spelling would then come from the first record, which can differ in case from the spelling `get_discovery_dataset_counts` reports, and the spec asks for one spelling per agency.

**Replace `ListDiscoveryDatasetsPage` with a smaller response model** holding `total_datasets` and `datasets`. Keeping the old model with optional page fields would let them reappear by accident.

**Remove `ListDiscoveryDatasetsDetails`'s fields; keep the class.** The class becomes a plain `BaseToolDetails` subclass with no fields, so `ListDiscoveryDatasetsTool.details` keeps its own type, and tests and future details have a place. Alternative: type `details` as `BaseToolDetails` and delete the class. Either works; keeping the class is the smaller change to the schema exports.

**Drop `offset` and `limit` from the listing service.** `ChatFacade.get_published_discovery_datasets` and `DiscoveryDatasetService.get_published_by_agency` take them only for this tool's pages. With no other callers, they go, together with the integration test that pages through the list. The ordering stays (the spec still requires it).

**Delete the CSV path completely:** `_ensure_csv_attached`, `_attach_csv`, `_csv_file_name`, `CSV_COLUMNS`, `CSV_ATTACHED_NOTE`, the per-instance locks and attached-agency set, and the `pandas`, `asyncio`, `math`, `re`, `logger`, `attachments_storage_factory` and `MediaTypes` imports they need. `ToolCaller.from_config` building new tool instances per response no longer matters to this tool; the test that relied on it goes.

**Stage heading:** `**{agency}**: {N} dataset(s)`, followed by the same per-dataset lines as today. An agency with no published records never reaches the stage list (it gets the not-found message), so the empty-page branch goes.

## Risks / Trade-offs

- [A large agency floods the agent's context: every entry carries its description, and the tool response, the stage and the agent's answer all grow with the list.] → Accepted by #861. The listing already selects only the descriptive columns, leaving out the indicator list and LLM summaries. If a real agency turns out too large, a cap or a description-free response can be added in a follow-up; the response's `total_datasets` keeps that change compatible.
- [Deployed channels keep tool descriptions that tell the agent about pages and a CSV, so the agent may tell the user a CSV is attached or try to page.] → The sample `tools.yaml` is updated, and the PR calls out that channel `description` and `mcpDescription` overrides must be updated on deployment.
- [An MCP client that cached the old schema still sends `page`.] → The argument is ignored and the client gets the whole list, which is a superset of any page.

## Migration Plan

Deploy the chat backend and update the tool's `description` and `mcpDescription` in each channel config that enables `list_discovery_datasets`; stale `pageSize` and `csvAttachmentTitle` keys can be removed at the same time but do no harm. No data migration. Rollback is redeploying the previous image; configs stay valid in both directions, since both versions ignore unknown detail keys.
