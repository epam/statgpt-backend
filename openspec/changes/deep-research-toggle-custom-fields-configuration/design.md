# Design

## Context

`ChannelCompletion._emit_form_schema` (`statgpt/app/application/channel_completion.py`) runs once at the end of every turn. It resolves the toggle value with `_resolve_deep_research_toggle` and calls `build_message_form_schema` (`statgpt/app/services/chat_facade.py`). That function returns one schema holding the `deep_research` control (a single-option buttons widget whose `const` is the value), the "Continue" button, or both. The SDK allows one `set_form_schema` per choice, which is why the two share one schema.

`aidial-sdk` 0.49.0 adds `Choice.set_configuration(dict)`. It streams `delta.custom_fields.configuration` and can be called once per choice, on an open choice that isn't closed. After epam/ai-dial-chat#10077, DIAL Chat overlays each assistant message's `custom_fields.configuration` booleans onto the user's `configuration_value`: live while streaming, and on reload for the assistant messages after the last user message. Keys the app doesn't send keep the user's values. That DIAL Chat no longer reads toggles from `form_schema`, and it renders only `starter` or `button` properties as in-chat buttons. Older DIAL Chat releases read the toggle only from `form_schema` and ignore `custom_fields`.

## Goals / Non-Goals

**Goals:**
- Work with both kinds of DIAL Chat releases. A deployment setting picks `custom_fields.configuration` for DIAL Chat with #10077, or the `form_schema` control for older releases.

**Non-Goals:**
- Detecting the DIAL Chat version at runtime. DIAL Chat sends nothing that identifies its release, so the operator states it.
- Changing how the toggle value is resolved, or how the incoming configuration is read. It still comes from the request's `custom_fields.configuration`. The SDK's `Request.get_configuration()` fallback to the last assistant message isn't needed: DIAL Chat always sends the user's configuration.
- Onboarding forms (`statgpt/app/services/onboarding.py`). They are real in-chat forms and stay as they are.

## Decisions

- **A boolean env setting, `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION`, default `false`.** It lives in `DialAppSettings` next to the other `DIAL_*` chat settings. The default keeps today's behaviour, so deploying the new StatGPT on an environment with an older DIAL Chat changes nothing. Alternative considered: a per-channel setting. Rejected because the DIAL Chat release is a property of the environment, not of a channel.
- **One emission path, switched in one place.** `_emit_turn_end_controls` (renamed from `_emit_form_schema`) resolves the toggle value once. With the setting on, it calls `choice.set_configuration(build_message_configuration(...))` and builds the form schema without the toggle. With it off, it passes the value to `build_message_form_schema` as before. `build_message_form_schema` keeps its signature; with `deep_research=None` it already returns the button-only schema, so both modes share one builder for the "Continue" button.
- **Send a partial configuration, `{"deep_research": <bool>}`, not the full `StatGPTConfiguration`.** DIAL Chat merges the keys it receives onto the user's values (`getLatestToolConfiguration`). Echoing the full configuration would overwrite fields such as `timezone` or `locale` with whatever this request carried, and only the toggle is server-driven. This is also the example #10077 gives. `build_message_configuration` owns the `deep_research` key, so it stays in step with the configuration field's name.
- **`_DEEP_RESEARCH_TITLE` stays.** The deployment-level configuration field uses it as its title, and the legacy `form_schema` control has to reuse that title for older DIAL Chat releases to pair the control with the toggle.
- **Never send both mechanisms.** On the new DIAL Chat, the `form_schema` control would be ignored, and on the old one `custom_fields` would be ignored. Sending both buys nothing and makes the payload depend on behaviour that DIAL Chat deliberately removed.

## Risks / Trade-offs

- [The setting doesn't match the deployed DIAL Chat] → The toggle stops updating: after a delivered report, a follow-up with the toggle still on starts a new Deep Research run. Nothing else breaks. Mitigation: the README ties the setting to epam/ai-dial-chat#10077, and the switch is made together with the DIAL Chat upgrade.
- [`set_configuration` is called on a closed choice, e.g. after an error path closes it] → The SDK raises. Mitigation: it is called where `set_form_schema` is called, which runs in the same conditions.
- [SDK jump from 0.45 to 0.49] → 0.46–0.49 drop Python 3.10, raise the `opentelemetry-instrumentation` lower bound to 0.64b0, and add Anthropic translator features. We use Python 3.13 with 0.66b2 locked, so we expect no impact. The full unit suite covers it.
- [Two code paths to keep] → The legacy path can be removed, with the setting, once no environment runs a DIAL Chat without #10077.

## Migration Plan

1. Release StatGPT with the setting off. Behaviour is unchanged on every environment.
2. When an environment upgrades to a DIAL Chat release that includes epam/ai-dial-chat#10077, set `DIAL_USE_CUSTOM_FIELDS_CONFIGURATION=true` there in the same rollout. Conversations stored with the old `form_schema` control stay readable, and the next turn sends `custom_fields.configuration`.
3. Rollback: flip the setting back together with a DIAL Chat downgrade. No StatGPT redeploy is needed.
4. Later, once all environments are on the new DIAL Chat, remove the legacy path and the setting in a separate change.

## Open Questions

- The exact DIAL Chat release version with #10077, to put in the README and release notes. This doesn't affect the implementation.
