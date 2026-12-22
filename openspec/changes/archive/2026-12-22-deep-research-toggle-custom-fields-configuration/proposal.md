# Proposal

## Why

StatGPT sets the "Deep research" toggle for the next turn through a `deep_research` control in the assistant message's `custom_content.form_schema`. This gives `form_schema` two meanings: a form to show in the chat, and a server-driven configuration update. DIAL Chat removed this coupling in epam/ai-dial-chat#10077. It is merged into `development` but not released yet. Once it is released, a `form_schema` control no longer changes the tools-menu toggles. Apps must send the value in the assistant message's `custom_fields.configuration` instead, which `aidial-sdk` 0.49.0 supports through `Choice.set_configuration`. Without this change, StatGPT can no longer turn the toggle off after a delivered report (issue #865). Environments upgrade DIAL Chat at different times, so StatGPT has to keep working with both kinds of DIAL Chat releases.

## What Changes

- New environment variable `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` (default `false`) selects how each assistant message carries the toggle value for the next turn:
  - `true`, for DIAL Chat with epam/ai-dial-chat#10077: as `custom_fields.configuration` = `{"deep_research": <bool>}`. `custom_content.form_schema` then carries only the "Continue" button, and a message without it has no `form_schema`.
  - `false`: as a `deep_research` control in `custom_content.form_schema`, as before, for older DIAL Chat releases.
- The two mechanisms are never sent together. On the new DIAL Chat, a `form_schema` control would show as a stray button in the chat.
- Bump `aidial-sdk` from `>=0.45.0,<0.46.0` to `>=0.49.0,<0.50.0`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `deep-research`: "Toggle reflects the next turn" now sends the value through `custom_fields.configuration` or `form_schema`, depending on `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION`. Its "Control absent" scenario, where the frontend falls back to off, now applies only with the setting off. A new "Custom fields value absent" scenario covers the setting on: DIAL Chat with #10077 keeps the user's current selection for keys the app doesn't send. "Toggle value for the next turn" and "Continue button after a deployment failure" no longer name the channel.
- `chat-error-handling`: "The Continue button doesn't depend on Deep Research" covers both channels for the toggle value next to the button.

## Impact

- Code: `statgpt/app/settings/dial_app.py` (new setting), `statgpt/app/services/chat_facade.py` (new `build_message_configuration`) and `statgpt/app/application/channel_completion.py` (`_emit_form_schema` renamed to `_emit_turn_end_controls`).
- Docs: `statgpt/app/README.md` environment variables.
- Tests: `tests/unit/app/application/test_deep_research_toggle_form_schema.py` (renamed to `test_deep_research_toggle_configuration.py`) and `test_channel_completion_state.py`.
- Dependencies: `aidial-sdk` 0.49.0. Versions 0.46–0.49 drop Python 3.10 and raise the `opentelemetry-instrumentation` lower bound to 0.64b0. Neither affects us: we use Python 3.13, and 0.66b2 is locked.
- Deployment: set `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION=true` together with the upgrade to a DIAL Chat release that includes epam/ai-dial-chat#10077. The StatGPT Helm chart may need the new variable. The StatGPT Portal Frontend doesn't read the `deep_research` control. Reading the incoming configuration is unchanged: it still comes from the request's `custom_fields.configuration`.
