# list-discovery-datasets-tool Specification

## Purpose

Lists one agency's discovery datasets (today, the metadata-only Grade C ones) for the agent page by page, and hands the user the agency's full list as a CSV attachment, so the agent can answer which datasets an agency has without loading the whole list into its context.

## Requirements

### Requirement: Lists one agency's published metadata-only datasets
The List Discovery Datasets tool (`type: LIST_DISCOVERY_DATASETS`, channel config field `list_discovery_datasets`) SHALL take a required `agency` and a 1-based `page` (default 1) and SHALL list the channel's published discovery records (status `INDEXED` or `OUTDATED`, see `discovery-dataset-records`) whose agency matches `agency` ignoring case and surrounding or repeated whitespace. The list SHALL be channel-wide and SHALL NOT depend on the caller.

#### Scenario: Agency matched ignoring case
- **WHEN** channel `alpha` has 3 published records of agency `Bank of Example (BOE)` and the agent calls the tool with `agency` = `bank of example  (boe)`
- **THEN** the response lists those 3 records

#### Scenario: Unpublished records are not listed
- **WHEN** an agency has 2 records with indexing status `INDEXED`, 1 with `OUTDATED` and 1 with `FAILED`
- **THEN** the tool lists 3 records and `total_datasets` is 3

#### Scenario: Page below 1
- **WHEN** the tool is called with `page` = 0
- **THEN** the call is rejected as having invalid arguments and nothing is listed

### Requirement: Stable order
The tool SHALL order an agency's records by name ignoring case, then by dataset ID ignoring case, so that consecutive pages neither overlap nor skip records while the records do not change.

#### Scenario: Ordered by name
- **WHEN** an agency's published records are named `Trade`, `balance of payments` and `Prices`
- **THEN** they are listed as `balance of payments`, `Prices`, `Trade`

### Requirement: Pages of a configurable size
The tool SHALL return the records of the requested page only, `details.page_size` records per page (a positive integer, default 25): page N holds the records at positions `(N-1) * page_size + 1` to `N * page_size` of the ordered list.

#### Scenario: Last partial page
- **WHEN** an agency has 60 published records, `page_size` is 25 and the tool is called with `page` = 3
- **THEN** the response lists records 51 to 60

#### Scenario: Default page size
- **WHEN** the tool config sets no `page_size` and an agency has 30 published records
- **THEN** page 1 lists 25 records

### Requirement: Pagination info
The response SHALL be a JSON object with `page`, `page_size`, `total_datasets` (the agency's published records), `total_pages` (`total_datasets` divided by `page_size`, rounded up) and `datasets`, so the agent can tell whether there is a next page. A page beyond the last SHALL return an empty `datasets` with the same totals.

#### Scenario: Totals
- **WHEN** an agency has 60 published records and `page_size` is 25
- **THEN** every page reports `total_datasets` = 60 and `total_pages` = 3

#### Scenario: Page beyond the last
- **WHEN** an agency has 60 published records, `page_size` is 25 and the tool is called with `page` = 4
- **THEN** `datasets` is empty and `total_pages` is 3

### Requirement: Dataset fields
Each listed dataset SHALL carry exactly the record's descriptive fields: `agency`, `dataset_id`, `name`, `description`, `url`, `reference_area`, `regional_coverage`, `time_coverage` and `frequency_coverage`, with their stored values. It SHALL NOT carry the indicator list (`indicators_coverage`), the derived indicator summary, or system fields: the record ID, the channel, validation and indexing state, and timestamps.

#### Scenario: No indicator list
- **WHEN** a listed record has 40 indicators in `indicators_coverage` and an `indicators_summary`
- **THEN** its entry has neither key, nor `indexing_status`, `validation_status` or `indexed_at`

### Requirement: Unknown agency
When the channel has no published record of the requested agency, the response SHALL say that no metadata-only datasets were found for it and SHALL list the agencies that have published records, one spelling per agency (spellings that differ only in case counting as one), sorted by name, so the agent can retry with an agency the tool matches. No CSV SHALL be attached.

#### Scenario: Agency name the tool does not match
- **WHEN** the channel has published records from `Bank of Example (BOE)` and `Statistics Office (STO)` and the tool is called with `agency` = `BOE`
- **THEN** the response says no metadata-only datasets were found for `BOE` and lists `Bank of Example (BOE)` and `Statistics Office (STO)`

#### Scenario: Channel without published records
- **WHEN** the channel has no published discovery records and the tool is called
- **THEN** the response says no metadata-only datasets were found and lists no agencies

### Requirement: Full list attached as a CSV
In the chat flow, the tool SHALL attach to the response a CSV of all of the agency's published records, not only the requested page, in the same order. Its columns SHALL be `agency`, `name`, `description`, `url`, `reference_area`, `regional_coverage`, `time_coverage` and `frequency_coverage`: no dataset ID and no indicator list. The CSV content SHALL NOT be part of the tool's response to the agent.

#### Scenario: CSV holds every page
- **WHEN** the agent calls the tool with `page` = 1 for an agency with 60 published records and `page_size` 25
- **THEN** the response to the agent lists 25 records and the attached CSV has 60 data rows and no `dataset_id` column

### Requirement: CSV attachment title
The CSV attachment SHALL be titled by `details.csv_attachment_title` (default `{agency} datasets`), with `{agency}` replaced by the agency's spelling as the Available Datasets tool reports it.

#### Scenario: Default title
- **WHEN** the tool config sets no `csv_attachment_title` and the agency's records are stored as `Bank of Example (BOE)`
- **THEN** the attachment is titled `Bank of Example (BOE) datasets`

### Requirement: One CSV per agency per response
Within one chat response, the CSV of an agency SHALL be attached at most once, however many times and with whichever matching spelling the tool is called for that agency, including concurrent calls. Calls for different agencies SHALL each attach their agency's CSV. A later response SHALL attach the CSV again when the tool is called there.

#### Scenario: Paging through the list
- **WHEN** within one response the agent calls the tool for agency `BOE` with `page` = 1 and then with `page` = 2
- **THEN** the response has one CSV attachment for that agency

#### Scenario: Concurrent calls
- **WHEN** the agent calls the tool for pages 1 and 2 of the same agency in one parallel tool-call batch
- **THEN** the response has one CSV attachment for that agency

#### Scenario: Two agencies
- **WHEN** within one response the agent calls the tool for agency `BOE` and for agency `STO`
- **THEN** the response has two CSV attachments, one per agency

### Requirement: The agent is told about the CSV
When the agency's CSV is attached to the current response, by this call or an earlier one, the response SHALL carry a `note` telling the agent that the user has the agency's full list as an attached CSV file. When the CSV could not be attached, the response SHALL carry no such `note`.

#### Scenario: Note on a later page
- **WHEN** the CSV for agency `BOE` was attached by a call for page 1 and the agent calls the tool for page 2 in the same response
- **THEN** the page 2 response carries the `note`

### Requirement: CSV failures do not fail the call
When building or uploading the CSV fails, the tool SHALL log the failure and still return the requested page, without the CSV `note`. A later call for the same agency in the same response SHALL try to attach the CSV again.

#### Scenario: Upload fails
- **WHEN** the CSV upload fails for a call with `page` = 1
- **THEN** the response lists page 1 with its pagination info, has no `note`, and no CSV is attached

### Requirement: Offered only while the discovery lookup is available
The tool SHALL be given to the Supreme Agent and listed over MCP only while the channel's discovery lookup is available (see `discovery-search`), the same gate under which the Available Datasets tool counts metadata-only datasets. Otherwise it SHALL be left out as if disabled.

#### Scenario: Lookup disabled
- **WHEN** a channel configures an enabled `list_discovery_datasets` tool and its `discoveryDatasets.enabled` is false
- **THEN** neither the Supreme Agent's tool list nor the MCP tool list contains the tool

### Requirement: MCP result
Over MCP, the tool SHALL return the same response as the agent tool, as text, and SHALL attach no CSV and carry no CSV `note`, since an MCP call has no chat response to attach to.

#### Scenario: MCP call
- **WHEN** an MCP client calls the tool for an agency with 30 published records
- **THEN** the result is the JSON of page 1 as one text block, without a `note`, and no file is uploaded

### Requirement: Readable result stage
In the chat flow, the tool's result stage SHALL show the user the requested page as a list: each dataset's name linked to its URL, with its reference area, time coverage and frequency coverage, headed by the page position and the agency's total. It SHALL NOT show the JSON response or the `note`. For an unknown agency the stage SHALL show the not-found message.

#### Scenario: Stage of a page
- **WHEN** page 1 is listed for an agency with 60 published records and `page_size` 25
- **THEN** the stage lists 25 dataset names linked to their URLs under a heading with page 1 of 3 and 60 datasets, and contains neither the JSON response nor the `note` text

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
