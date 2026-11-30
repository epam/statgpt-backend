# Tasks

## 1. Prompt rules (prompt only)

- [x] 1.1 Add rule 8 (no unit or scale conversions) and query example 4 (declining a percent-to-fraction request) to `defaultNoCalculationsSection` in `statgpt/app/default_prompts/assets/supreme_agent.yaml` per design D1.
- [x] 1.2 Add rules 5 (cite values exactly, with their unit, keeping the `%` sign) and 6 (no added digits or trailing zeros) to `defaultDataPresentationSection` per design D2. Keep the section free of new `{}` placeholders, since it is rendered as a template.

## 2. Full-precision note in the data system message

- [x] 2.1 Add the abstract `DataResponse.llm_decimal_places` property in `statgpt/common/data/base/dataset.py`. Implement it in `Sdmx21DataResponse` from `dataset.config.decimal_places` and use it in `llm_visual_dataframe` / `llm_csv_dataframe`. Verify with a parametrized test in `tests/unit/common/data/sdmx/v21/test_sdmx21_data_response_rounding.py`.
- [x] 2.2 In `DataQueryArtifactDisplayer._get_data_message`, append the rounded-values note when `llm_decimal_places` is set (design D3). Verify in `tests/unit/app/chains/test_data_query_llm_values.py` that the note appears with 3 decimal places and is absent without rounding.

## 3. Verification

- [x] 3.1 Run `make format`, `make lint` and the related unit tests (`tests/unit/app/chains`, `tests/unit/app/mcp`, `tests/unit/common/data/sdmx/v21`). All must pass.
- [x] 3.2 Manually replay the reported cases on a local deployment with a dataset that sets `decimalPlaces`: ask for inflation in percent, then for the values as fractions, for the values "without percentages", and for 10 decimal places. The agent must decline the conversion, keep the `%` sign, and point to the data attachments instead of padding zeros.

## Workflow follow-up

- Mention in the PR description that channels which override `noCalculationsSection` or `dataPresentationSection` keep the old behavior until they add the new rules.
- Sync the delta into `openspec/specs/data-query-agent-response/spec.md` and archive the change after review.
