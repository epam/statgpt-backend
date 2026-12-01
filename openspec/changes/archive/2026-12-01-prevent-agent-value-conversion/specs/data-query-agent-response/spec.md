# Spec Delta

## MODIFIED Requirements

### Requirement: Fetched data reaches the model in a system message
After each agent step that called Data Query, the fetched data of that step's calls SHALL be added to the agent history as one system message, responses for the same dataset merged into one block. Each block SHALL hold the data as TSV in `<DATA>` tags, in the values the dataset config transforms for the LLM, with columns prefixed `DIMENSION:` or `ATTRIBUTE:` and coded columns split into `_ID` and `_Name`, and SHALL tell the model the user sees the data in the UI and to cite exact values.

#### Scenario: One dataset fetched
- **WHEN** a Data Query call returns a table for `STAT:EXR`
- **THEN** the next system message carries that table as TSV between `<DATA>` and `</DATA>`

## ADDED Requirements

### Requirement: Rounded values point to full-precision attachments
When the dataset config rounds the values (`decimalPlaces`), the dataset's block in the data system message SHALL tell the model to how many decimal places they are rounded, that the data attachments shown to the user contain the raw data with full precision, and to point the user to them instead of adding digits or trailing zeros when asked for more precision. Rationale: asked for more decimals, the model otherwise pads the rounded values with zeros.

#### Scenario: Rounded values
- **WHEN** the `STAT:CPI` dataset config sets `decimalPlaces` to 3 and a Data Query call returns a table for it
- **THEN** its block says the values are rounded to 3 decimal places and that the data attachments shown to the user contain the raw data with full precision

#### Scenario: Values not rounded
- **WHEN** the `STAT:EXR` dataset config sets no `decimalPlaces` and a Data Query call returns a table for it
- **THEN** its block carries no note about rounding or precision

#### Scenario: More precision requested
- **WHEN** the values were rounded to 3 decimal places and the user asks for them with 10 decimal places
- **THEN** the agent does not pad the values with zeros and points the user to the data attachments for full precision

### Requirement: Agent cites retrieved values unconverted
The default Supreme Agent prompt SHALL instruct the agent to cite data values exactly as the tools return them, always with their unit, and never to convert them to other units or scales. A conversion SHALL count as a calculation the agent cannot perform. Rationale: a converted value can be wrong, and a value that loses its `%` sign reads a hundred times larger.

#### Scenario: Conversion requested
- **WHEN** the agent retrieved inflation for France in 2020 as `0.943` percent and the user asks for the values as fractions
- **THEN** the agent says it cannot convert the values and cites `0.943%`

#### Scenario: Values requested without percentages
- **WHEN** the agent retrieved inflation in percent and the user asks for the values "without percentages"
- **THEN** the agent still cites them with the `%` sign, never as bare numbers
