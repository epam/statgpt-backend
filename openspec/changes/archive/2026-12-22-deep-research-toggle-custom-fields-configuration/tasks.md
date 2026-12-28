# Tasks

## 1. SDK upgrade

- [x] 1.1 Change `aidial-sdk[telemetry]` in `pyproject.toml` to `>=0.49.0,<0.50.0` and run `poetry lock`. Verify that `poetry.lock` resolves `aidial-sdk` 0.49.x and that `make test_unit` still passes before any code change.

## 2. Setting

- [x] 2.1 Add `dial_use_custom_fields_configuration` (alias `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION`, default `false`) to `DialAppSettings` in `statgpt/app/settings/dial_app.py`, and document it in the environment variables table of `statgpt/app/README.md`. Verify with `make lint`.

## 3. Toggle value through either channel

- [x] 3.1 In `statgpt/app/services/chat_facade.py`, add `build_message_configuration(deep_research=...)`, which returns `{"deep_research": <bool>}`. Keep `build_message_form_schema` for the legacy control and the "Continue" button. Keep `_DEEP_RESEARCH_TITLE`, which the configuration field and the legacy control use. Update the comment on `_DEEP_RESEARCH_FIELD`. Verify with `make lint`.
- [x] 3.2 In `statgpt/app/application/channel_completion.py`, rename `_emit_form_schema` to `_emit_turn_end_controls`. With the setting on, it calls `choice.set_configuration(...)` when Deep Research is available, and sends a `form_schema` only for the "Continue" button. With it off, it sends the toggle and the button in one `form_schema`, as before. Verify with the tests in 3.3 and 3.4.
- [x] 3.3 Rewrite `tests/unit/app/application/test_deep_research_toggle_form_schema.py` as `test_deep_research_toggle_configuration.py`. It should cover the `{"deep_research": <bool>}` payload, the legacy schema shape and the button-only schema; the toggle resolution cases; emission in both modes; and nothing emitted when Deep Research is unavailable and no button is due. Verify the tests pass.
- [x] 3.4 In `tests/unit/app/application/test_channel_completion_state.py`, run the toggle-related tests in both modes through a parametrized `use_custom_fields` fixture. Cover the spec scenarios "Failure with a session kept", "Button and Deep Research toggle together", "Button with the toggle in custom fields" and "Channel without Deep Research". Verify the tests pass.
- [x] 3.5 Update docstrings and comments that describe the toggle as only a `form_schema` control. Verify with `grep`.

## 4. Integration checks

- [x] 4.1 Run `make format`, `make lint` and `make test_unit`, and verify they all pass apart from the known order-dependent failures in `test_oidc_auth_settings.py` and `test_chat_facade_configuration.py`.
- [x] 4.2 Run `openspec validate deep-research-toggle-custom-fields-configuration --strict` and verify it passes.

## Workflow follow-up

- Add `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION` to the StatGPT Helm chart if it lists the chat backend's variables.
- Set `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION=true` on each environment together with its upgrade to a DIAL Chat release that includes epam/ai-dial-chat#10077.
- Remove the legacy path and the setting once no environment runs an older DIAL Chat.
- Archive the change after review, so the `deep-research` and `chat-error-handling` main specs are updated.
