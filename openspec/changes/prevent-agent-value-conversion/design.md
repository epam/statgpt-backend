# Design

## Context

See `proposal.md` for the failures. The relevant parts as they work today:

- **Values the agent reads:** `Sdmx21DataResponse.llm_visual_dataframe` applies the dataset config to the values: `fraction_to_percent` converts the listed series to percentages and `decimal_places` rounds them, keeping the first significant digit of small values. The user's attachments (table, Plotly grid, CSV file) are built from the untransformed frames and keep full precision.
- **System message:** after each agent step that called Data Query, `DataQueryArtifactDisplayer.get_system_message_content` adds one system message with each dataset's values as TSV in `<DATA>` tags, followed by "The data itself is shown to user in the table view in the UI. If citing the data, make sure to use the exact values from the table." Nothing says the values are rounded.
- **Prompt:** the "No Calculations" section forbids analysis, trends and aggregates, but not conversions. Nothing says to keep the unit of a value or not to add precision.

## Goals / Non-Goals

**Goals:**
- The agent declines unit and scale conversions and cites values as returned, with their unit.
- When asked for more precision than it was given, the agent points the user to the data attachments instead of padding the values.

**Non-Goals:**
- No code-level enforcement, e.g. checking the answer's numbers against the data.
- No change to the rounding itself or to `fraction_to_percent`.
- No change to the MCP response: MCP clients are third-party agents with their own instructions.

## Decisions

### D1. Conversions belong to "No Calculations"
Add rule 8 to `defaultNoCalculationsSection`: do not convert values to other units or scales, since a conversion is a calculation too. Add query example 4 showing the agent declining a percent-to-fraction request and citing the value in percent. Alternative: a guardrail. Rejected: the agent prompt already owns the no-calculations rule, so extending it keeps one source of truth.

### D2. Units belong to "Data Presentation"
Add rule 5 to `defaultDataPresentationSection`: cite values exactly as returned and always with their unit, keeping the `%` sign even when the user asks for values "without percentages". The rule against adding digits or trailing zeros lives only in the note of D3, so the prompt and the note do not repeat it. The `%` example is explicit because dropping the sign is the most harmful failure: the number stays, so the user cannot tell it is wrong.

### D3. Full-precision note in the data system message, only when rounded
Append a note to the dataset's block in the system message: the values are rounded to N decimal places, the data attachments shown to the user contain the raw data with full precision, and the agent should point the user there instead of adding digits. Alternative: a standing instruction in the agent prompt, alone or next to the note. Rejected: the note sits next to the data it describes and is only sent when it applies; repeating it in the prompt adds nothing.

To know whether the values were rounded, `DataResponse` gets an abstract `llm_decimal_places` property (the decimal places the `llm_*` frames are rounded to, `None` when they are not). `Sdmx21DataResponse` returns its dataset config's `decimal_places` and uses the property for its own rounding, so the note and the rounding cannot disagree.

## Risks / Trade-offs

- Prompt rules are not guaranteed to be followed -> replay the reported conversations before release; code enforcement stays a non-goal.
- Channels that override `noCalculationsSection` or `dataPresentationSection` do not get the new rules -> mention it in the PR description.
- With `fraction_to_percent`, the agent reads percentages while the attachments keep fractions. The note says the attachments hold the raw data, so a user sent there sees fractions; the note does not say the unit differs, to avoid inviting the agent to convert.
- The note repeats for every rounded dataset in a step -> it is short; with `toolResponseMaxCells` the step holds few datasets.
