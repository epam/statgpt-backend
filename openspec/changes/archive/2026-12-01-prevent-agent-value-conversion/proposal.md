# Proposal

## Why

Issue #847, a follow-up to #793 (values the model reads are rounded to the dataset's `decimalPlaces`). When users ask the Supreme Agent to present the retrieved values differently, it rewrites them itself instead of citing them as the Data Query tool returned them:

- **Conversions:** asked to show percentages as fractions (or the other way round), the agent converts the values. A conversion is a calculation, which the agent must not do, and it can get it wrong.
- **Dropped percent sign:** asked for "values instead of percentages", the agent sometimes keeps the number and only drops the `%` sign, so `0.943%` reads as `0.943`, a value a hundred times larger.
- **Fake precision:** asked for more decimals than the rounded value has, the agent pads it with trailing zeros, e.g. `0.9430000000`. The full-precision values are in the data attachments the user already has, but the agent is never told so.

## What Changes

- The Supreme Agent prompt (`supreme_agent.yaml`) will forbid converting values to other units or scales, e.g. between percentages, fractions and shares or between thousands and millions, as part of the "No Calculations" section, with an example of declining a percent-to-fraction request.
- The "Data Presentation" section will require citing values exactly as the tools return them, always with their unit (keeping the `%` sign).
- When a dataset's values are rounded (`decimalPlaces` set), the system message that carries the fetched data will tell the agent how many decimal places they are rounded to, that the data attachments shown to the user contain the raw data with full precision, and to point the user there instead of adding digits or trailing zeros. Datasets without rounding get no note.

The prompt changes are prompt-only; no code check enforces them.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `data-query-agent-response`: the system message carrying the fetched data notes rounding and full-precision attachments ("Rounded values point to full-precision attachments", new requirement); the agent cites the retrieved values unconverted and with their unit ("Agent cites retrieved values unconverted", new requirement).

## Impact

- Prompts: `defaultNoCalculationsSection` and `defaultDataPresentationSection` in `statgpt/app/default_prompts/assets/supreme_agent.yaml`. Channels that override `noCalculationsSection` or `dataPresentationSection` keep their own text until they add the new rules.
- Code: `DataQueryArtifactDisplayer._get_data_message` (`statgpt/app/chains/data_query/data_query_artifacts_displayer.py`); a new `DataResponse.llm_decimal_places` property (`statgpt/common/data/base/dataset.py`), implemented by `Sdmx21DataResponse`.
- Tests: `tests/unit/app/chains/test_data_query_llm_values.py`, `tests/unit/common/data/sdmx/v21/test_sdmx21_data_response_rounding.py`.
- The MCP response is unchanged: MCP clients are third-party agents with their own instructions.
- No API, configuration, schema-migration or frontend changes.
