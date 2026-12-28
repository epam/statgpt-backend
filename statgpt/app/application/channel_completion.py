import itertools
import json
import logging
from collections.abc import Iterable
from datetime import datetime

import openai
from aidial_client.types.model import ModelPricing
from aidial_sdk.chat_completion import ChatCompletion, Choice, Message, Request, Response, Role
from aidial_sdk.deployment.configuration import ConfigurationRequest, ConfigurationResponse
from aidial_sdk.exceptions import HTTPException as DIALException
from aidial_sdk.exceptions import InternalServerError
from langchain_core.messages import AIMessage

from statgpt.app.chains import MainChainFactory
from statgpt.app.chains.deep_research import DeepResearchFailedError
from statgpt.app.chains.parameters import ChainParameters
from statgpt.app.config import ChainParametersConfig as ParamsConfig
from statgpt.app.config import StateVarsConfig
from statgpt.app.schemas import DeepResearchSession
from statgpt.app.schemas.dial_app_configuration import StatGPTConfiguration
from statgpt.app.security import create_auth_context
from statgpt.app.services.chat_facade import (
    ChannelServiceFacade,
    build_message_configuration,
    build_message_form_schema,
)
from statgpt.app.settings.dial_app import dial_app_settings
from statgpt.app.utils.dial_exceptions import ForbiddenDeploymentException, RateLimitException
from statgpt.app.utils.dial_stages import optional_timed_stage
from statgpt.app.utils.message_history import (
    CommandOnlyMessageError,
    History,
    InvalidHistoryError,
    dump_dial_messages,
)
from statgpt.common.auth.auth_context import AuthContext
from statgpt.common.schemas.enums import InvocationSource
from statgpt.common.schemas.token_usage import TokenUsagePricedItem
from statgpt.common.settings.application import application_settings
from statgpt.common.settings.dial import dial_settings
from statgpt.common.settings.langchain import langchain_settings
from statgpt.common.utils import dial_client_factory
from statgpt.common.utils.callbacks import (
    LCMessageLoggerAsync,
    LLMCallDurationCallback,
    TokenUsageByModelsCallback,
)
from statgpt.common.utils.dial.model_pricing import ModelPricingAuthContext, ModelPricingGetter
from statgpt.common.utils.llm_call_duration_context import llm_call_duration_context
from statgpt.common.utils.token_usage_context import TokenUsageManager, token_usage_context
from statgpt.common.utils.token_usage_utils import TokenUsageCostCalculator, TokenUsageDisplayer

_log = logging.getLogger(__name__)

_INVALID_HISTORY_MESSAGE = (
    "This conversation contains a message that cannot be processed. Please start a new chat."
)
_COMMAND_ONLY_MESSAGE = (
    "Your message contains only commands. Please add your question and send it again."
)
# Ends the error of a turn that carries the "Continue" button: a streamed turn that failed
# in a resumable way after the agent called a tool (see `chat-error-handling`).
CONTINUE_NOTE = (
    'Press "Continue" (or type "continue") to pick up from where the response stopped:'
    ' what was already done is kept. "Try again" starts over from your last message and repeats'
    " that work, so the response takes longer and uses more tokens."
)


class ChannelCompletion(ChatCompletion):

    def __init__(self, deployment_id: str) -> None:
        self._deployment_id = deployment_id

    async def chat_completion(self, request: Request, response: Response) -> None:
        start_time = datetime.now()
        _log.info(f"{self._deployment_id=}")

        if request.custom_fields and request.custom_fields.configuration:
            configuration = StatGPTConfiguration.model_validate(request.custom_fields.configuration)
        else:
            configuration = StatGPTConfiguration()

        _log.debug(f"StatGPTConfiguration: {configuration}")

        # Take memory snapshot at request start (only in debug mode)
        if application_settings.memory_debug:
            from statgpt.common.utils.memory_profiler import memory_profiler

            memory_profiler.take_snapshot(
                f"request_start_{self._deployment_id}_{start_time.isoformat()}"
            )

        try:
            service = await ChannelServiceFacade.get_channel(self._deployment_id)
        except Exception as e:
            _log.error(e)
            raise DIALException(
                status_code=404,
                code="deployment_not_found",
                message="The API deployment for this resource does not exist.",
            )
        await self._channel_completion(request, response, service, start_time, configuration)

    async def configuration(self, request: ConfigurationRequest) -> ConfigurationResponse | dict:
        try:
            service = await ChannelServiceFacade.get_channel(self._deployment_id)
        except Exception as e:
            _log.error(e)
            raise DIALException(
                status_code=404,
                code="deployment_not_found",
                message="The API deployment for this resource does not exist.",
            )
        auth_context = await create_auth_context(
            request,
            bearer_token_required=service.channel_config.bearer_token_required,
        )
        return await service.get_dial_channel_configuration(auth_context)

    @classmethod
    async def _channel_completion(
        cls,
        request: Request,
        response: Response,
        service: ChannelServiceFacade,
        start_time: datetime,
        configuration: StatGPTConfiguration,
    ) -> None:
        main_chain_factory = MainChainFactory(service.channel_config)
        chain = await main_chain_factory.create_chain()
        dial_exception: DIALException | None = None
        # The turn failed in a way "Continue" can resume from, if the turn has something to continue.
        resumable_failure = False
        with response.create_choice() as choice:
            try:
                auth_context = await create_auth_context(
                    request,
                    bearer_token_required=service.channel_config.bearer_token_required,
                )
            except DIALException:
                raise
            except Exception:
                _log.exception("Error creating auth context")
                raise InternalServerError(
                    message="An internal error occurred while processing your request."
                )

            inputs = {
                ParamsConfig.REQUEST: request,
                ParamsConfig.AUTH_CONTEXT: auth_context,
                ParamsConfig.CHOICE: choice,
                ParamsConfig.DATA_SERVICE: service,
                ParamsConfig.STATE: cls.init_state(request),
                ParamsConfig.SKIP_OUT_OF_SCOPE_CHECK: dial_app_settings.skip_out_of_scope_check,
                ParamsConfig.START_OF_REQUEST: start_time,
                ParamsConfig.CONFIGURATION: configuration,
                ParamsConfig.INVOCATION_SOURCE: InvocationSource.AGENT,
                # Fresh index space: every annotation relayed during this response takes its
                # index from this counter, whichever tool relays it.
                ParamsConfig.ANNOTATION_INDEX_SPACE: itertools.count(),
            }

            callbacks: list = []
            if langchain_settings.use_custom_logger_callback:
                callbacks.append(LCMessageLoggerAsync())
            if dial_app_settings.track_llm_call_durations:
                callbacks.append(LLMCallDurationCallback())

            with (
                llm_call_duration_context(
                    enabled=dial_app_settings.track_llm_call_durations
                ) as duration_manager,
                token_usage_context() as token_usage_manager,
            ):
                callbacks.append(TokenUsageByModelsCallback())
                state = ChainParameters.get_state(inputs)  # default in case of error
                try:
                    # Interceptors run while building the history and may update `state`
                    # (e.g. the `!show_debug_stages` command),
                    # so build it before reading debug flags from the state.
                    inputs[ParamsConfig.HISTORY] = await History.from_dial_with_interceptors(
                        messages=request.messages, state=state, data_service=service
                    )

                    name = '[DEBUG] Performance of request'
                    debug = state.get(StateVarsConfig.SHOW_DEBUG_STAGES, False)
                    with optional_timed_stage(choice=choice, name=name, enabled=debug) as stage:
                        inputs[ParamsConfig.PERFORMANCE_STAGE] = stage
                        chains_response: dict = await chain.ainvoke(
                            inputs, config={'callbacks': callbacks}  # type: ignore[typeddict-item]
                        )
                    state = ChainParameters.get_state(chains_response)
                    state[StateVarsConfig.ERROR] = None
                except CommandOnlyMessageError as e:
                    # Fully explained by the command stripping, so no message dump is needed.
                    _log.info(f"Command-only user message: {e}")
                    choice.append_content(_COMMAND_ONLY_MESSAGE)
                    state[StateVarsConfig.ERROR] = str(e)
                except InvalidHistoryError as e:
                    _log.warning(f"Invalid message history: {e}")
                    choice.append_content(_INVALID_HISTORY_MESSAGE)
                    state[StateVarsConfig.ERROR] = str(e)
                    state[StateVarsConfig.RECEIVED_MESSAGES] = dump_dial_messages(request.messages)
                except DIALException as e:
                    _log.warning(f"Request rejected: {e.message}")
                    raise
                except DeepResearchFailedError as e:
                    _log.warning("Deep Research failed", exc_info=e)
                    # keep the failed Deep Research call in the history for later turns
                    ChainParameters.get_history(inputs).dump_state(state)
                    state[StateVarsConfig.ERROR] = str(e)
                    dial_exception = DIALException(
                        message=e.display_message,
                        status_code=500,
                        display_message=e.display_message,
                    )
                    resumable_failure = True
                except openai.RateLimitError as e:
                    _log.warning("openai.RateLimitError", exc_info=e)
                    if ParamsConfig.HISTORY in inputs:
                        # keep the finished tool calls, so "Continue" doesn't run them again
                        ChainParameters.get_history(inputs).dump_state(state)
                    state[StateVarsConfig.ERROR] = str(e)
                    dial_exception = RateLimitException.from_openai_error(e)
                    resumable_failure = True
                except openai.PermissionDeniedError as e:
                    _log.warning("openai.PermissionDeniedError", exc_info=e)
                    state[StateVarsConfig.ERROR] = str(e)
                    dial_exception = ForbiddenDeploymentException.from_openai_error(e)
                except openai.BadRequestError as e:
                    _log.exception("openai.BadRequestError")
                    if isinstance(error := e.body, dict) and error.get("code") == "content_filter":
                        raise DIALException(status_code=400, **error) from None

                    choice.append_content("An error occurred while processing your request.")
                    state[StateVarsConfig.ERROR] = str(e)
                except openai.ContentFilterFinishReasonError as e:
                    _log.exception("openai.ContentFilterFinishReasonError")
                    raise DIALException(
                        message=str(e), status_code=400, param="prompt", code="content_filter"
                    ) from None
                except Exception as e:
                    _log.exception("Exception")
                    choice.append_content("An error occurred while processing your request.")
                    state[StateVarsConfig.ERROR] = str(e)

                # A failed turn never reaches the chain's own state update; keep the check's
                # result, so a stopped refusal still counts on later turns.
                state[StateVarsConfig.OUT_OF_SCOPE] = ChainParameters.is_out_of_scope(inputs)
                state[StateVarsConfig.OUT_OF_SCOPE_REASONING] = (
                    ChainParameters.get_out_of_scope_reasoning(inputs)
                )

                priced_usage = await cls._calc_token_usage_costs(token_usage_manager)

                if duration_manager is not None:
                    state[StateVarsConfig.LLM_CALL_DURATIONS] = [
                        item.to_rounded_dict() for item in duration_manager.get_durations()
                    ]

            token_usage_config = service.channel_config.token_usage
            show_cost_stage = (
                not token_usage_config.debug_only or state[StateVarsConfig.SHOW_DEBUG_STAGES]
            )
            with optional_timed_stage(
                choice=choice, name=token_usage_config.stage_name, enabled=show_cost_stage
            ) as stage:
                if stage:
                    table = TokenUsageDisplayer.as_markdown_table(priced_usage)
                    stage.append_content(table)

            # A non-streaming response holds only the error, so there is nothing to continue.
            continuable = (
                resumable_failure and bool(request.stream) and cls._has_work_to_continue(inputs)
            )
            if dial_exception and continuable:
                dial_exception.display_message = (
                    f"{dial_exception.display_message}\n\n{CONTINUE_NOTE}"
                )
            await cls._emit_turn_end_controls(
                service,
                auth_context,
                state,
                configuration,
                choice,
                continue_button=continuable,
            )
            if dial_exception:
                state[StateVarsConfig.ERROR_DISPLAY_MESSAGE] = dial_exception.display_message
            cls.set_dial_state(state, choice)
            if dial_exception:
                raise dial_exception

    @staticmethod
    def _has_work_to_continue(inputs: dict) -> bool:
        """Whether the turn holds a tool call of the agent, which "Try again" would discard.

        Configured tool calls and system notes don't count, nor does content sent to the user.
        """
        if ParamsConfig.HISTORY not in inputs:
            return False
        history = ChainParameters.get_history(inputs)
        return any(
            isinstance(message, AIMessage) and message.tool_calls
            for message in history.get_tool_messages()
        )

    @classmethod
    async def _emit_turn_end_controls(
        cls,
        service: ChannelServiceFacade,
        auth_context: AuthContext,
        state: dict,
        configuration: StatGPTConfiguration,
        choice: Choice,
        *,
        continue_button: bool,
    ) -> None:
        """Send the "Deep research" toggle value for the next turn, where Deep Research is
        available, and the "Continue" button.

        With `DIAL_SEND_CONFIGURATION_IN_CUSTOM_FIELDS` the toggle value goes to the message's
        `custom_fields.configuration` and the form schema holds only the button. Otherwise both
        share the form schema, as older DIAL Chat releases read the toggle from it; the SDK allows
        one form schema per choice.
        """
        deep_research: bool | None = None
        if await service.channel_config.is_deep_research_available_for(auth_context):
            deep_research = cls._resolve_deep_research_toggle(state, configuration)

        use_custom_fields = dial_app_settings.dial_send_configuration_in_custom_fields
        if use_custom_fields and deep_research is not None:
            choice.set_configuration(build_message_configuration(deep_research=deep_research))

        form_schema = build_message_form_schema(
            deep_research=None if use_custom_fields else deep_research,
            continue_button=continue_button,
        )
        if form_schema is not None:
            choice.set_form_schema(form_schema)

    @staticmethod
    def _resolve_deep_research_toggle(state: dict, configuration: StatGPTConfiguration) -> bool:
        """The value the "Deep research" toggle should hold on the next request."""
        if state.get(StateVarsConfig.DEEP_RESEARCH_REPORT_DELIVERED) or state.get(
            StateVarsConfig.DEEP_RESEARCH_AUTO_DEACTIVATED
        ):
            return False
        if DeepResearchSession.from_state(state) is not None:
            return True
        return configuration.deep_research

    @staticmethod
    def _latest_response_state(messages: list[Message]) -> dict | None:
        """State of the latest assistant message that has one. A stopped response has no state."""
        for message in reversed(messages[:-1]):
            if message.role != Role.ASSISTANT:
                continue
            if message.custom_content and message.custom_content.state:
                return message.custom_content.state
        return None

    @classmethod
    def init_state(cls, request: Request) -> dict:
        defaults = {
            # set default commands values from env vars
            StateVarsConfig.SHOW_DEBUG_STAGES: dial_app_settings.dial_show_debug_stages,
            StateVarsConfig.CMD_OUT_OF_SCOPE_ONLY: dial_app_settings.cmd_out_of_scope_only,
            StateVarsConfig.CMD_RAG_PREFILTER_ONLY: dial_app_settings.cmd_rag_prefilter_only,
            StateVarsConfig.CMD_SKIP_DATA_QUERY_SUMMARIZATION: dial_app_settings.cmd_skip_data_query_summarization,
            StateVarsConfig.CMD_SKIP_TOOLS_EXECUTION: dial_app_settings.cmd_skip_tools_execution,
        }

        # for some commands, we set their values to be the same as
        # in the latest assistant response that has a state (if available)
        if state := cls._latest_response_state(request.messages):
            if (show_debug_stages := state.get(StateVarsConfig.SHOW_DEBUG_STAGES)) is not None:
                defaults[StateVarsConfig.SHOW_DEBUG_STAGES] = show_debug_stages
            if (dr_session := state.get(StateVarsConfig.DEEP_RESEARCH_SESSION)) is not None:
                defaults[StateVarsConfig.DEEP_RESEARCH_SESSION] = dr_session

        return defaults

    @classmethod
    async def _calc_token_usage_costs(
        cls, token_usage_manager: TokenUsageManager
    ) -> list[TokenUsagePricedItem]:
        usage = token_usage_manager.get_usage()

        models = {item.model for item in usage}
        models_pricing = await cls._load_pricing(models)

        priced_usage = TokenUsageCostCalculator(models_pricing).get_token_usage_with_costs(usage)
        return priced_usage

    @staticmethod
    async def _load_pricing(models: Iterable[str]) -> dict[str, ModelPricing]:
        async with dial_client_factory(
            base_url=dial_settings.url, api_key=ModelPricingAuthContext().api_key
        ) as dial:
            getter = ModelPricingGetter(dial)

            res = {}
            for model in models:
                if pricing := await getter.get_model_pricing(model):
                    res[model] = pricing
        return res

    @staticmethod
    def set_dial_state(state: dict, choice: Choice) -> None:
        # Deep Research progress may take up to ~1 MB: log its size instead of its content.
        loggable = dict(state)
        if (session := loggable.get(StateVarsConfig.DEEP_RESEARCH_SESSION)) is not None:
            size = len(json.dumps(session, default=str))
            loggable[StateVarsConfig.DEEP_RESEARCH_SESSION] = f"<{size} chars>"
        _log.info(f"setting following DIAL state: {loggable}")
        choice.set_state(state)
