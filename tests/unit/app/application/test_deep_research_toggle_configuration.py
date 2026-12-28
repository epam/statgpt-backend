"""Tests for the per-message Deep Research toggle value (#683, #865).

Once Deep Research delivers its final report the session is dropped, but the "Deep research"
toggle in the DIAL Chat UI stays armed because the deployment `configuration` schema is static per
deployment. To disarm it without extra user interaction, every assistant turn sends the value the
toggle should hold on the next request:

- report delivered this turn  -> off (disarm, so the follow-up hits the normal, cheap agent);
- query check skipped the run  -> off (the query was answered directly, #745);
- run still in progress        -> on  (clarification / plan turns keep the toggle armed);
- otherwise                    -> mirror the user's current selection (stays re-armable).

With `DIAL_SEND_CONFIGURATION_IN_CUSTOM_FIELDS` the value goes to `custom_fields.configuration` and the
`form_schema` carries only the "Continue" button. Without it, the value is a `deep_research`
control in the `form_schema`, which older DIAL Chat releases read.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from statgpt.app.application.channel_completion import ChannelCompletion
from statgpt.app.config import StateVarsConfig
from statgpt.app.schemas import DeepResearchSession, DeepResearchTurn
from statgpt.app.schemas.dial_app_configuration import StatGPTConfiguration
from statgpt.app.services.chat_facade import build_message_configuration, build_message_form_schema
from statgpt.app.settings.dial_app import dial_app_settings


def _session_state(*turns: DeepResearchTurn) -> dict:
    return {
        StateVarsConfig.DEEP_RESEARCH_SESSION: DeepResearchSession(turns=list(turns)).model_dump(
            mode="json"
        )
    }


@pytest.fixture
def custom_fields_configuration(monkeypatch) -> None:
    monkeypatch.setattr(dial_app_settings, "dial_send_configuration_in_custom_fields", True)


@pytest.fixture
def legacy_form_schema(monkeypatch) -> None:
    monkeypatch.setattr(dial_app_settings, "dial_send_configuration_in_custom_fields", False)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ payload shape ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_configuration_carries_only_the_toggle() -> None:
    """DIAL Chat merges the keys onto the user's configuration, so other fields are left out."""
    assert build_message_configuration(deep_research=True) == {"deep_research": True}
    assert build_message_configuration(deep_research=False) == {"deep_research": False}


def test_legacy_form_schema_reuses_configuration_field_name_and_title() -> None:
    """Older DIAL Chat releases update the existing toggle only when the control reuses the
    configuration field's name and title."""
    schema = build_message_form_schema(deep_research=True, continue_button=False)

    prop = schema["properties"]["deep_research"]
    assert prop["title"] == "Deep research"
    assert prop["type"] == "boolean"
    assert prop["dial:widget"] == "buttons"


@pytest.mark.parametrize("value", [True, False])
def test_legacy_form_schema_carries_the_value_via_const(value: bool) -> None:
    schema = build_message_form_schema(deep_research=value, continue_button=False)

    options = schema["properties"]["deep_research"]["oneOf"]
    assert [opt["const"] for opt in options] == [value]


def test_legacy_toggle_only_schema_is_unchanged() -> None:
    """The toggle-only schema stays exactly what older DIAL Chat releases have been getting (#683)."""
    schema = build_message_form_schema(deep_research=True, continue_button=False)

    assert schema == {
        "additionalProperties": False,
        "properties": {
            "deep_research": {
                "dial:widget": "buttons",
                "oneOf": [
                    {
                        "const": True,
                        "dial:widgetOptions": {
                            "confirmationMessage": None,
                            "populateText": None,
                            "submit": False,
                        },
                        "title": "Deep research",
                    }
                ],
                "title": "Deep research",
                "type": "boolean",
            }
        },
        "required": ["deep_research"],
        "title": "MessageForm",
        "type": "object",
    }


def _continue_option(schema: dict) -> dict:
    prop = schema["properties"]["button"]
    assert prop["type"] == "string"
    assert prop["dial:widget"] == "buttons"
    assert "description" not in prop
    [option] = prop["oneOf"]
    return option


def test_button_only_schema() -> None:
    """DIAL Chat renders buttons only from a `button` or `starter` property (#831)."""
    schema = build_message_form_schema(deep_research=None, continue_button=True)

    assert list(schema["properties"]) == ["button"]
    assert _continue_option(schema) == {
        "const": "continue",
        "title": "Continue",
        "dial:widgetOptions": {
            "confirmationMessage": None,
            "populateText": "Continue",
            "submit": True,
            "isErrorAction": True,
        },
    }


def test_legacy_toggle_and_button_share_one_schema() -> None:
    schema = build_message_form_schema(deep_research=False, continue_button=True)

    assert list(schema["properties"]) == ["deep_research", "button"]
    assert schema["properties"]["deep_research"]["oneOf"][0]["const"] is False
    assert _continue_option(schema)["const"] == "continue"


def test_no_schema_without_toggle_or_button() -> None:
    assert build_message_form_schema(deep_research=None, continue_button=False) is None


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ toggle resolution ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_report_delivered_this_turn_disarms_even_if_selection_was_on() -> None:
    """The delivery turn disarms the toggle; without this the next message would silently launch a
    fresh, expensive run. The report-delivered flag wins over the (still true) user selection."""
    state = {StateVarsConfig.DEEP_RESEARCH_REPORT_DELIVERED: True}
    configuration = StatGPTConfiguration(deep_research=True)

    assert ChannelCompletion._resolve_deep_research_toggle(state, configuration) is False


def test_query_answered_directly_disarms_even_if_selection_was_on() -> None:
    """When the query check answers the query directly instead of starting a run, the toggle is
    disarmed as after a delivered report, so the follow-up does not go to Deep Research again."""
    state = {StateVarsConfig.DEEP_RESEARCH_AUTO_DEACTIVATED: True}
    configuration = StatGPTConfiguration(deep_research=True)

    assert ChannelCompletion._resolve_deep_research_toggle(state, configuration) is False


def test_run_in_progress_stays_armed() -> None:
    """A clarification / plan-for-approval turn keeps the session alive, so the toggle stays on."""
    state = _session_state(DeepResearchTurn(user_message="q", assistant_content="which region?"))
    configuration = StatGPTConfiguration(deep_research=True)

    assert ChannelCompletion._resolve_deep_research_toggle(state, configuration) is True


def test_normal_turn_mirrors_user_selection_off() -> None:
    assert (
        ChannelCompletion._resolve_deep_research_toggle(
            {}, StatGPTConfiguration(deep_research=False)
        )
        is False
    )


def test_normal_turn_mirrors_user_selection_on() -> None:
    """A deliberately re-armed toggle with no session yet (e.g. a run that errored before saving a
    session, left as-is for retry) keeps the toggle on."""
    assert (
        ChannelCompletion._resolve_deep_research_toggle(
            {}, StatGPTConfiguration(deep_research=True)
        )
        is True
    )


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ emission + gating ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def _service(*, available: bool) -> MagicMock:
    service = MagicMock()
    service.channel_config.is_deep_research_available_for = AsyncMock(return_value=available)
    return service


async def _emit(
    *, available: bool, state: dict, deep_research: bool, continue_button: bool
) -> MagicMock:
    choice = MagicMock()
    await ChannelCompletion._emit_turn_end_controls(
        _service(available=available),
        auth_context=MagicMock(),
        state=state,
        configuration=StatGPTConfiguration(deep_research=deep_research),
        choice=choice,
        continue_button=continue_button,
    )
    return choice


@pytest.mark.usefixtures("legacy_form_schema")
async def test_legacy_sends_toggle_in_form_schema() -> None:
    state = _session_state(DeepResearchTurn(user_message="q", assistant_content="a"))

    choice = await _emit(available=True, state=state, deep_research=True, continue_button=False)

    choice.set_configuration.assert_not_called()
    choice.set_form_schema.assert_called_once_with(
        build_message_form_schema(deep_research=True, continue_button=False)
    )


@pytest.mark.usefixtures("legacy_form_schema")
async def test_legacy_toggle_and_button_are_sent_together() -> None:
    choice = await _emit(available=True, state={}, deep_research=False, continue_button=True)

    choice.set_configuration.assert_not_called()
    choice.set_form_schema.assert_called_once_with(
        build_message_form_schema(deep_research=False, continue_button=True)
    )


@pytest.mark.usefixtures("custom_fields_configuration")
async def test_sends_toggle_in_configuration_and_no_form_schema() -> None:
    state = _session_state(DeepResearchTurn(user_message="q", assistant_content="a"))

    choice = await _emit(available=True, state=state, deep_research=True, continue_button=False)

    choice.set_configuration.assert_called_once_with({"deep_research": True})
    choice.set_form_schema.assert_not_called()


@pytest.mark.usefixtures("custom_fields_configuration")
async def test_report_delivered_sends_toggle_off() -> None:
    state = {StateVarsConfig.DEEP_RESEARCH_REPORT_DELIVERED: True}

    choice = await _emit(available=True, state=state, deep_research=True, continue_button=False)

    choice.set_configuration.assert_called_once_with({"deep_research": False})


@pytest.mark.usefixtures("custom_fields_configuration")
async def test_button_travels_in_form_schema_next_to_the_configuration() -> None:
    choice = await _emit(available=True, state={}, deep_research=False, continue_button=True)

    choice.set_configuration.assert_called_once_with({"deep_research": False})
    choice.set_form_schema.assert_called_once_with(
        build_message_form_schema(deep_research=None, continue_button=True)
    )


@pytest.mark.parametrize("use_custom_fields", [False, True])
async def test_skips_emission_when_deep_research_unavailable(
    monkeypatch, use_custom_fields: bool
) -> None:
    """No toggle exists in the UI when Deep Research is unavailable, so without the "Continue"
    button nothing is emitted."""
    monkeypatch.setattr(
        dial_app_settings, "dial_send_configuration_in_custom_fields", use_custom_fields
    )

    choice = await _emit(available=False, state={}, deep_research=False, continue_button=False)

    choice.set_configuration.assert_not_called()
    choice.set_form_schema.assert_not_called()


@pytest.mark.parametrize("use_custom_fields", [False, True])
async def test_button_only_when_deep_research_unavailable(
    monkeypatch, use_custom_fields: bool
) -> None:
    monkeypatch.setattr(
        dial_app_settings, "dial_send_configuration_in_custom_fields", use_custom_fields
    )

    choice = await _emit(available=False, state={}, deep_research=False, continue_button=True)

    choice.set_configuration.assert_not_called()
    choice.set_form_schema.assert_called_once_with(
        build_message_form_schema(deep_research=None, continue_button=True)
    )
