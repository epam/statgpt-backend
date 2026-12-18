## MODIFIED Requirements

### Requirement: Toggle reflects the next turn
Each assistant message SHALL carry the value the toggle should have on the next request, as the static configuration schema cannot hold it, and only when Deep Research is available to the caller. With `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` on, the value SHALL be sent as `custom_fields.configuration` = `{"deep_research": <bool>}` and SHALL NOT be in `custom_content.form_schema`. With it off (the default, for DIAL Chat releases without epam/ai-dial-chat#10077), it SHALL be a `deep_research` control in `form_schema`, and no `custom_fields.configuration` SHALL be sent.

#### Scenario: Control absent
- **WHEN** an assistant message carries no `deep_research` control, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` off
- **THEN** the frontend falls back to the configuration default, off

#### Scenario: Custom fields value absent
- **WHEN** an assistant message carries no `deep_research` key in `custom_fields.configuration`, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` on
- **THEN** the frontend keeps the toggle at the user's current selection

#### Scenario: Value in custom fields
- **WHEN** a streamed turn completes on a channel where Deep Research is available, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` on
- **THEN** its message carries `custom_fields.configuration` with `deep_research` and no `form_schema`

#### Scenario: Value in the form schema
- **WHEN** a streamed turn completes on a channel where Deep Research is available, with `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` off
- **THEN** its message carries a `form_schema` with the `deep_research` control and no `custom_fields.configuration`

#### Scenario: Deep Research unavailable
- **WHEN** a streamed turn runs a data query and then fails with a rate limit, on a channel where Deep Research is unavailable to the caller
- **THEN** its message has no `custom_fields.configuration`, and its `form_schema` has the "Continue" button and no `deep_research` property

### Requirement: Toggle value for the next turn
The toggle value SHALL be false on the turn that delivered the final report or on which the query check rejected the query; true while a session is in progress; otherwise the user's current selection.

#### Scenario: Report delivered
- **WHEN** a turn delivers the final report
- **THEN** it sets the toggle value to false, so the follow-up goes to the normal agent

#### Scenario: Clarification pending
- **WHEN** a turn ends with a clarifying question
- **THEN** it keeps the toggle value true

### Requirement: Continue button after a deployment failure
A streamed turn that ends with a Deep Research deployment failure SHALL carry the same "Continue" button as a rate-limited turn (see `chat-error-handling`), along with the toggle value. It SHALL carry the button whether or not a session was kept, because the failed call and its error stay in the history for the next turn. A non-streaming turn SHALL NOT carry the button.

#### Scenario: Failure with a session kept
- **WHEN** Deep Research sends a state and then fails during the stream of a streamed turn
- **THEN** the response carries a `form_schema` with the "Continue" button and the toggle value true, then the DIAL error

#### Scenario: Failure with no session
- **WHEN** the Deep Research deployment cannot be reached on the first call of a session, in a streamed turn
- **THEN** the response still carries the "Continue" button, and on "Continue" the agent sees the failed call in the history while a new session is started

#### Scenario: Other Deep Research failure
- **WHEN** a Deep Research tool call fails with an exception that is not a deployment error
- **THEN** the answer ends with the standard failure text and has no "Continue" button
