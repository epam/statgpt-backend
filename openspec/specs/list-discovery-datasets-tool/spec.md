# list-discovery-datasets-tool Specification

## Purpose
Lists one agency's discovery datasets (today, the metadata-only Grade C ones) for the agent and the user in one call, so the agent can answer which datasets an agency has without paging through the list.

## Requirements

### Requirement: Lists one agency's published metadata-only datasets
The List Discovery Datasets tool (`type: LIST_DISCOVERY_DATASETS`, channel config field `list_discovery_datasets`) SHALL take a required `agency` as its only argument and SHALL list the channel's published discovery records (status `INDEXED` or `OUTDATED`, see `discovery-dataset-records`) whose agency matches `agency` ignoring case and surrounding or repeated whitespace. The list SHALL be channel-wide and SHALL NOT depend on the caller.

#### Scenario: Agency matched ignoring case
- **WHEN** channel `alpha` has 3 published records of agency `Bank of Example (BOE)` and the agent calls the tool with `agency` = `bank of example  (boe)`
- **THEN** the response lists those 3 records

#### Scenario: Unpublished records are not listed
- **WHEN** an agency has 2 records with indexing status `INDEXED`, 1 with `OUTDATED` and 1 with `FAILED`
- **THEN** the tool lists 3 records and `total_datasets` is 3

#### Scenario: No page argument
- **WHEN** the tool's argument schema is shown to the agent or listed over MCP
- **THEN** it has `agency` and no `page`

#### Scenario: Page below 1
- **WHEN** a client still sends a `page` argument, such as `page` = 0, for an agency with 30 published records
- **THEN** the argument is ignored, the call is not rejected and the response lists all 30 records

### Requirement: Stable order
The tool SHALL order an agency's records by name ignoring case, then by dataset ID ignoring case, so that the list comes in the same order on every call while the records do not change.

#### Scenario: Ordered by name
- **WHEN** an agency's published records are named `Trade`, `balance of payments` and `Prices`
- **THEN** they are listed as `balance of payments`, `Prices`, `Trade`

### Requirement: Whole list in one response
The response SHALL be a JSON object with `total_datasets` (the number of the agency's published records) and `datasets` (all of them, in the stable order), so one call gives the agent the agency's whole list. It SHALL NOT carry pagination fields (`page`, `page_size`, `total_pages`) or a `note`.

#### Scenario: Large agency in one call
- **WHEN** an agency has 60 published records and the tool is called once
- **THEN** the response lists all 60 records and reports `total_datasets` = 60

#### Scenario: No pagination fields
- **WHEN** the tool lists an agency's records
- **THEN** the response has neither `page`, `page_size`, `total_pages` nor `note`

### Requirement: Dataset fields
Each listed dataset SHALL carry exactly the record's descriptive fields: `agency`, `dataset_id`, `name`, `description`, `url`, `reference_area`, `regional_coverage`, `time_coverage` and `frequency_coverage`, with their stored values. It SHALL NOT carry the indicator list (`indicators_coverage`), the derived indicator summary, or system fields: the record ID, the channel, validation and indexing state, and timestamps.

#### Scenario: No indicator list
- **WHEN** a listed record has 40 indicators in `indicators_coverage` and an `indicators_summary`
- **THEN** its entry has neither key, nor `indexing_status`, `validation_status` or `indexed_at`

### Requirement: Unknown agency
When the channel has no published record of the requested agency, the response SHALL say that no metadata-only datasets were found for it and SHALL list the agencies that have published records, one spelling per agency (spellings that differ only in case counting as one), sorted by name, so the agent can retry with an agency the tool matches.

#### Scenario: Agency name the tool does not match
- **WHEN** the channel has published records from `Bank of Example (BOE)` and `Statistics Office (STO)` and the tool is called with `agency` = `BOE`
- **THEN** the response says no metadata-only datasets were found for `BOE` and lists `Bank of Example (BOE)` and `Statistics Office (STO)`

#### Scenario: Channel without published records
- **WHEN** the channel has no published discovery records and the tool is called
- **THEN** the response says no metadata-only datasets were found and lists no agencies

### Requirement: No attachment
The tool SHALL NOT attach a file to the chat response or upload one, whatever the agency and however many times it is called in a response.

#### Scenario: Chat call
- **WHEN** within one response the agent calls the tool for agency `BOE` and for agency `STO`
- **THEN** the response has no attachment from the tool and no file is uploaded

### Requirement: Offered only while the discovery lookup is available
The tool SHALL be given to the Supreme Agent and listed over MCP only while the channel's discovery lookup is available (see `discovery-search`), the same gate under which the Available Datasets tool counts metadata-only datasets. Otherwise it SHALL be left out as if disabled.

#### Scenario: Lookup disabled
- **WHEN** a channel configures an enabled `list_discovery_datasets` tool and its `discoveryDatasets.enabled` is false
- **THEN** neither the Supreme Agent's tool list nor the MCP tool list contains the tool

### Requirement: MCP result
Over MCP, the tool SHALL return the same response as the agent tool, as text.

#### Scenario: MCP call
- **WHEN** an MCP client calls the tool for an agency with 30 published records
- **THEN** the result is one text block with the JSON of all 30 records and `total_datasets` = 30, and no file is uploaded

### Requirement: Readable result stage of the whole list
In the chat flow, the tool's result stage SHALL show the user all of the agency's listed datasets as a list: each dataset's name linked to its URL, with its reference area, time coverage and frequency coverage, headed by the agency and its total. It SHALL NOT show the JSON response. For an unknown agency the stage SHALL show the not-found message.

#### Scenario: Stage of a large agency
- **WHEN** the tool lists an agency with 60 published records
- **THEN** the stage lists 60 dataset names linked to their URLs under a heading with the agency and 60 datasets, without a page position, and does not contain the JSON response

### Requirement: Requires the Available Datasets tool to name the agencies
A channel config whose `list_discovery_datasets` tool is enabled SHALL be rejected unless `available_datasets` is configured, enabled and has `details.include_metadata_only_datasets` set to true, because the agent names the agency as the Available Datasets tool does. The error SHALL name both tools and the flag. A disabled `list_discovery_datasets` tool SHALL NOT be checked. Whether the discovery lookup is enabled SHALL NOT affect this check.

#### Scenario: Valid pairing
- **WHEN** a channel config enables `list_discovery_datasets` and `available_datasets` with `include_metadata_only_datasets` true
- **THEN** the config is accepted

#### Scenario: Flag off
- **WHEN** a channel config enables `list_discovery_datasets` and `available_datasets` with `include_metadata_only_datasets` false
- **THEN** the config is rejected and the error names `list_discovery_datasets`, `available_datasets` and `include_metadata_only_datasets`

#### Scenario: Available Datasets missing
- **WHEN** a channel config enables `list_discovery_datasets` and configures no `available_datasets` tool, or a disabled one
- **THEN** the config is rejected

#### Scenario: Tool disabled
- **WHEN** a channel config sets `list_discovery_datasets.enabled` to false and `include_metadata_only_datasets` is false
- **THEN** the config is accepted

#### Scenario: Lookup disabled
- **WHEN** a channel config pairs the two tools validly and its `discoveryDatasets.enabled` is false
- **THEN** the config is accepted and the tool is left out of the tool lists
