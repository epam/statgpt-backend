# Spec Delta

## ADDED Requirements

### Requirement: Whole list in one response
The response SHALL be a JSON object with `total_datasets` (the number of the agency's published records) and `datasets` (all of them, in the stable order), so one call gives the agent the agency's whole list. It SHALL NOT carry pagination fields (`page`, `page_size`, `total_pages`) or a `note`.

#### Scenario: Large agency in one call
- **WHEN** an agency has 60 published records and the tool is called once
- **THEN** the response lists all 60 records and reports `total_datasets` = 60

#### Scenario: No pagination fields
- **WHEN** the tool lists an agency's records
- **THEN** the response has neither `page`, `page_size`, `total_pages` nor `note`

### Requirement: No attachment
The tool SHALL NOT attach a file to the chat response or upload one, whatever the agency and however many times it is called in a response.

#### Scenario: Chat call
- **WHEN** within one response the agent calls the tool for agency `BOE` and for agency `STO`
- **THEN** the response has no attachment from the tool and no file is uploaded

### Requirement: Readable result stage of the whole list
In the chat flow, the tool's result stage SHALL show the user all of the agency's listed datasets as a list: each dataset's name linked to its URL, with its reference area, time coverage and frequency coverage, headed by the agency and its total. It SHALL NOT show the JSON response. For an unknown agency the stage SHALL show the not-found message.

#### Scenario: Stage of a large agency
- **WHEN** the tool lists an agency with 60 published records
- **THEN** the stage lists 60 dataset names linked to their URLs under a heading with the agency and 60 datasets, without a page position, and does not contain the JSON response

## MODIFIED Requirements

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

### Requirement: Unknown agency
When the channel has no published record of the requested agency, the response SHALL say that no metadata-only datasets were found for it and SHALL list the agencies that have published records, one spelling per agency (spellings that differ only in case counting as one), sorted by name, so the agent can retry with an agency the tool matches.

#### Scenario: Agency name the tool does not match
- **WHEN** the channel has published records from `Bank of Example (BOE)` and `Statistics Office (STO)` and the tool is called with `agency` = `BOE`
- **THEN** the response says no metadata-only datasets were found for `BOE` and lists `Bank of Example (BOE)` and `Statistics Office (STO)`

#### Scenario: Channel without published records
- **WHEN** the channel has no published discovery records and the tool is called
- **THEN** the response says no metadata-only datasets were found and lists no agencies

### Requirement: MCP result
Over MCP, the tool SHALL return the same response as the agent tool, as text.

#### Scenario: MCP call
- **WHEN** an MCP client calls the tool for an agency with 30 published records
- **THEN** the result is one text block with the JSON of all 30 records and `total_datasets` = 30, and no file is uploaded

## REMOVED Requirements

### Requirement: Pages of a configurable size
**Reason**: The tool returns the agency's whole list in one call (#861), so there are no pages and no `page_size` detail.
**Migration**: Call the tool once per agency without `page`. Channel configs can drop `details.pageSize`; it is ignored if left.

### Requirement: Pagination info
**Reason**: With no pages, `page`, `page_size` and `total_pages` carry no information.
**Migration**: Use `total_datasets` and the length of `datasets` (see "Whole list in one response").

### Requirement: Full list attached as a CSV
**Reason**: The agent gets the whole list in one call and shows it in the chat, so the CSV only repeats it.
**Migration**: None; the list is in the tool response and the result stage.

### Requirement: CSV attachment title
**Reason**: No CSV is attached.
**Migration**: Channel configs can drop `details.csvAttachmentTitle`; it is ignored if left.

### Requirement: One CSV per agency per response
**Reason**: No CSV is attached.
**Migration**: None.

### Requirement: The agent is told about the CSV
**Reason**: No CSV is attached, so the response has no `note`.
**Migration**: None.

### Requirement: CSV failures do not fail the call
**Reason**: No CSV is built or uploaded, so it cannot fail.
**Migration**: None.

### Requirement: Readable result stage
**Reason**: The stage showed one page under a page position. It is replaced by "Readable result stage of the whole list", which shows all of the agency's datasets.
**Migration**: None.
