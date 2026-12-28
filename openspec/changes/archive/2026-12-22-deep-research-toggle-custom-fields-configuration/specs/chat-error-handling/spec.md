## MODIFIED Requirements

### Requirement: The Continue button doesn't depend on Deep Research
The "Continue" button SHALL NOT depend on Deep Research: where Deep Research is unavailable to the caller, the `form_schema` SHALL hold only the button. Where the Deep Research toggle is shown, the toggle value SHALL travel with the button: in the same `form_schema` with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` off, or in the message's `custom_fields.configuration` with it on (see `deep-research`).

#### Scenario: Button and Deep Research toggle together
- **WHEN** a streamed turn on a channel with Deep Research available runs a data query and then fails with a rate limit, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` off
- **THEN** its `form_schema` has both the `deep_research` control and the "Continue" button

#### Scenario: Button with the toggle in custom fields
- **WHEN** a streamed turn on a channel with Deep Research available runs a data query and then fails with a rate limit, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` on
- **THEN** its `form_schema` has only the "Continue" button, and its `custom_fields.configuration` has `deep_research`

#### Scenario: Channel without Deep Research
- **WHEN** a streamed turn runs a data query and then fails with a rate limit, on a channel with no `deep_research` tool
- **THEN** its `form_schema` has the "Continue" button and no `deep_research` control, and the message has no `custom_fields.configuration`
