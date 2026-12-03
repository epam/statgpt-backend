import re
from typing import Any

from pydantic import AliasChoices, Field, PositiveInt, PrivateAttr, model_validator

from statgpt.common.config import LLMModelsEnum
from statgpt.common.config import utils as config_utils

from .base import BaseYamlModel
from .custom_content_rewrite import CustomContentRewriteRule
from .enums import (
    AttachmentsTarget,
    AvailableDatasetsHeaderFormat,
    AvailableDatasetsVersion,
    RAGVersion,
)
from .mcp_meta import McpMeta
from .model_config import LLMModelConfig


class FakeCall(BaseYamlModel):
    tool_call_id: str = Field(description="The tool call id of the fake call")
    args: str = Field(default="{}", description="Fake call arguments as JSON string")


class StageRules(BaseYamlModel):
    pattern: str | None = Field(
        default=None,
        description=(
            "Regex pattern matched against the rendered display name of a stage."
            " Prefer `key` instead when matching pipeline stages, since display names can be renamed via config."
        ),
    )
    key: str | None = Field(
        default=None,
        description=(
            "Stable logical key of the stage, matched exactly."
            " Use this for pipeline stages so visibility rules survive display-name renames."
        ),
    )
    debug_only: bool = Field(
        description="Whether the stage is only shown in debug mode. If False, it is always shown."
    )

    @model_validator(mode="after")
    def _require_pattern_or_key(self) -> "StageRules":
        if (self.pattern is None) == (self.key is None):
            raise ValueError("StageRules must specify exactly one of `pattern` or `key`.")
        return self


class ToolStageNames(BaseYamlModel):
    tool_call_name: str | None = Field(
        default=None,
        description="The stage name of the tool call. Supports {} placeholders for tool args",
    )
    tool_result_name: str | None = Field(
        default=None,
        description="The stage name of the tool result, supports {} placeholders for tool args",
    )


class StagesConfig(ToolStageNames):
    debug_only: bool = Field(
        default=True,
        description=(
            "A general setting that determines whether all tool stages will be displayed in debug mode only."
            " Might be overridden by rules defined in the `rule` field."
        ),
    )
    rules: list[StageRules] = Field(
        default_factory=list, description="The rules for displaying stages"
    )

    def is_stage_debug(self, key: str | None = None, name: str | None = None) -> bool:
        """Check if the stage should be displayed in debug mode only.

        Rules with `key` are matched exactly against `key`; rules with `pattern` are
        regex-matched against `name`. The first matching rule wins. Falls back to the
        config-level `debug_only` default.
        """
        for rule in self.rules:
            if rule.key is not None and key is not None and rule.key == key:
                return rule.debug_only
            if rule.pattern is not None and name is not None and re.match(rule.pattern, name):
                return rule.debug_only
        return self.debug_only


class StageDescriptor(BaseYamlModel):
    """Runtime descriptor for a configured stage.

    `name` is the (configurable) display name set via YAML.
    `key` is the stable logical key — a private attribute set by the parent model
    based on the descriptor's field name, so it cannot be overridden from YAML.
    """

    name: str
    _key: str = PrivateAttr(default="")

    @property
    def key(self) -> str:
        return self._key

    def is_debug(self, stages_config: StagesConfig) -> bool:
        return stages_config.is_stage_debug(key=self._key, name=self.name)


class BaseToolDetails(BaseYamlModel):
    class Prompts(BaseYamlModel):
        system_prompt: str | None = Field(default=None)

    # TODO: Remove the `prompt` field from here and move it to the appropriate tool details.
    prompts: Prompts = Field(default_factory=Prompts)
    fake_call: FakeCall | None = Field(
        default=None,
        description="If not None, a fake call to this tool will be created at the start of the conversation.",
    )
    stages_config: StagesConfig = Field(default_factory=StagesConfig)  # type: ignore


class RewriteRulesMixin(BaseYamlModel):
    rewrite_rules: list[CustomContentRewriteRule] = Field(
        default_factory=list,
        description=(
            "Rules modifying the annotations and attachments received from the sub-deployment"
            " (e.g. replacing DIAL file links with public ones)."
            " Rules are checked in order and only the first matching rule is applied to an item."
        ),
    )


class FileRagDetails(BaseToolDetails, RewriteRulesMixin):
    version: RAGVersion
    """RAG backend. `GENERIC` targets a Generic RAG DIAL application, reusing the same
    chat-completions transport (only the RAG configuration payload and metadata shape differ);
    point `deployment_id` at the generic-rag application id and `metadata_endpoint` at its
    `/channel/metadata` route. `DIAL` targets the legacy DIAL RAG service and is deprecated
    in favor of `GENERIC`."""

    # For Dial RAG / Generic RAG:
    deployment_id_raw: str = Field(
        default="statgpt-dial-rag-pgvector",
        validation_alias=AliasChoices("deployment_id", "deploymentId"),
        description="The DIAL deployment ID to use for the file RAG tool. Supports $env:{VAR} syntax.",
        serialization_alias="deploymentId",
    )
    metadata_endpoint_raw: str = Field(
        default="/indexing/documents/metadata",
        validation_alias=AliasChoices("metadata_endpoint", "metadataEndpoint"),
        description="The metadata endpoint path for the RAG service. Supports $env:{VAR} syntax. "
        "For GENERIC RAG, use the full DIAL application route, e.g. "
        "'/v1/deployments/<app>/route/channel/metadata'.",
        serialization_alias="metadataEndpoint",
    )
    prefilter_llm_model_config: LLMModelConfig = Field(default_factory=LLMModelConfig)
    always_show_stages: bool = Field(
        default=False,
        description=(
            "If enabled, the stages received from the DIAL RAG will always be shown."
            " Otherwise, they will be displayed depending on the conversation debug flag."
        ),
    )
    attachment_url_override: str | None = Field(
        default=None,
        deprecated="`attachment_url_override` is deprecated; use `rewrite_rules` instead.",
        description=(
            "Deprecated. Superseded by `rewrite_rules`, which also cover annotations and stage"
            " attachments. Replace the attachment `reference_url` with this value if provided."
            " If None, the original URL will be used. Applied after `rewrite_rules`."
        ),
    )
    attachments_target: AttachmentsTarget = Field(
        default=AttachmentsTarget.stage,
        description=(
            "Where the attachments returned by the RAG are attached."
            " `stage` attaches them to the tool-result stage (default);"
            " `choice` attaches them to the assistant message instead."
            " The RAG answer is always appended to the stage."
        ),
    )
    decoder_of_latest: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping the publication type to a function that generates a time range "
        "corresponding to the 'latest'",
    )

    def get_deployment_id(self) -> str:
        return config_utils.replace_env(self.deployment_id_raw)

    def get_metadata_endpoint(self) -> str:
        return config_utils.replace_env(self.metadata_endpoint_raw)

    def get_attachment_url_override(self) -> str | None:
        # read via __dict__: attribute access on a deprecated field emits a DeprecationWarning
        attachment_url_override: str | None = self.__dict__.get("attachment_url_override")
        if attachment_url_override is None or not attachment_url_override.strip():
            return None
        return config_utils.replace_env(attachment_url_override.strip())


class WebSearchDetails(BaseToolDetails):
    class Domains(BaseYamlModel):
        field_name: str = Field(description="Argument field name in web search tool")
        field_description: str = Field(description="Argument field description in web search tool")
        allowed_values: list[str] = Field(
            description="The list of allowed domains for the web search tool"
        )

    deployment_id_raw: str = Field(
        validation_alias=AliasChoices("deployment_id", "deploymentId"),
        description="The DIAL deployment_id of the web search agent. Supports $env:{VAR} syntax.",
        serialization_alias="deploymentId",
    )
    domains: Domains | None = Field(
        default=None, description="The list of allowed domains for the web search tool"
    )
    always_show_stages: bool = Field(
        default=False,
        description=(
            "If enabled, the stages received from the DIAL WEB RAG will always be shown."
            " Otherwise, they will be displayed depending on the conversation debug flag."
        ),
    )
    urls_only: bool = Field(
        default=False,
        description=(
            "If disabled, the tool returns the response from the DIAL WEB RAG."
            " Otherwise, it returns only the URLs of the attachments."
        ),
    )

    def get_deployment_id(self) -> str:
        return config_utils.replace_env(self.deployment_id_raw)


class WebSearchAgentDetails(BaseToolDetails):
    deployment_id_raw: str = Field(
        validation_alias=AliasChoices("deployment_id", "deploymentId"),
        description="The DIAL deployment_id of the web search agent. Supports $env:{VAR} syntax.",
        serialization_alias="deploymentId",
    )
    configuration: dict[str, Any] | None = Field(
        default=None, description="The configuration for the web search agent"
    )
    system_prompt: str | None = Field(
        default=None,
        description="The system prompt for the web search agent.",
    )
    always_show_stages: bool = Field(
        default=False,
        description=(
            "If enabled, the stages received from the agent will always be shown."
            " Otherwise, they will be displayed depending on the conversation debug flag."
        ),
    )
    urls_only: bool = Field(
        default=False,
        description=(
            "If disabled, the tool returns the response from the agent."
            " Otherwise, it returns only the URLs of the attachments."
        ),
    )

    def get_deployment_id(self) -> str:
        return config_utils.replace_env(self.deployment_id_raw)


class ResumeStagesConfig(ToolStageNames):
    """Stage names of the internal tool that resumes an in-progress Deep Research session.

    Kept apart from the start tool's `stages_config`: the resume call carries a different argument
    (`message`), so the two cannot share placeholders. `debug_only` / `rules` are absent on purpose
    — resume-stage visibility follows the start tool, and the stages streamed by the Deep Research
    deployment are still governed by `stages_config`."""

    tool_call_name: str | None = Field(
        default="Researching: {query}",
        description=(
            "The stage name of the resume tool call, named from the session as it was before the"
            " call. Supports the {query} (Deep Research's latest research query, or the original"
            " question if it stored none), {original_question} (the question the session was"
            " started with) and {message} placeholders."
        ),
    )
    tool_result_name: str | None = Field(
        default="Research result: {query}",
        description=(
            "The stage name of the resume tool result, named from the session as it is after the"
            " call. Supports the {query} (Deep Research's latest research query, or the original"
            " question if it stored none), {original_question} (the question the session was"
            " started with) and {message} placeholders."
        ),
    )
    missing_question_name: str = Field(
        default="Continue researching",
        description=(
            "The stage name used instead of a template that references {query} or"
            " {original_question} when neither can be retrieved from the session."
        ),
    )


class DeepResearchQueryCheckConfig(BaseYamlModel):
    """The check that runs before a new Deep Research session is started.

    A cheap LLM call decides whether the user's query suits Deep Research. If it does not (e.g.
    "What can you do?"), the turn is handled as a normal Supreme Agent turn instead of launching a
    slow, expensive Deep Research run. Messages sent while a session is in progress (answers to
    clarifying questions, plan approval) are never checked."""

    enabled: bool = Field(
        default=True,
        description=(
            "Whether the check runs. When disabled, every message sent with Deep Research mode"
            " turned on starts a Deep Research session."
        ),
    )
    llm_model_config: LLMModelConfig = Field(
        default_factory=LLMModelConfig,
        description="The LLM model configuration for the check.",
    )
    timeout_seconds: float = Field(
        default=10,
        gt=0,
        description=(
            "The time limit of the check, in seconds, including the model client's retries. If the"
            " check does not finish in time, Deep Research is started. Raise it for a slow (e.g."
            " reasoning) model."
        ),
    )
    excluded_topics: list[str] | None = Field(
        default=None,
        description=(
            "Topics and kinds of questions Deep Research should not handle; such queries are"
            " answered as a normal turn. If null, the default topics are used (questions about the"
            " assistant's capabilities, tools or available content, navigation help, term"
            " definitions and concept explanations, small talk)."
            " Messages that are not research questions are not handled by Deep Research either way."
        ),
    )
    deactivation_message_to_user: str = Field(
        default=(
            "_Deep Research was not started: this request does not require in-depth research,"
            " so it is answered directly._"
        ),
        description=(
            "The message shown to the user, before the answer, when the check decides that the"
            " query does not suit Deep Research. If empty, no message is shown."
        ),
    )


class DeepResearchDetails(BaseToolDetails, RewriteRulesMixin):
    deployment_id_raw: str = Field(
        validation_alias=AliasChoices("deployment_id", "deploymentId"),
        description="The DIAL deployment_id of the Deep Research application. Supports $env:{VAR} syntax.",
        serialization_alias="deploymentId",
    )
    system_prompt: str | None = Field(
        default=None,
        description="The system prompt for the Deep Research application.",
    )
    access_claim_value_raw: str | None = Field(
        default=None,
        validation_alias=AliasChoices("access_claim_value", "accessClaimValue"),
        serialization_alias="accessClaimValue",
        description=(
            "Authorization role that grants access to Deep Research. Supports $env:{VAR} syntax."
            " When unset, Deep Research is advertised and runnable for every user on a channel"
            " that has the tool enabled. When set, the caller's DIAL roles — resolved from their"
            " access token via DIAL's user-info endpoint — must include this value, otherwise the"
            " toggle is hidden and the mode cannot be forced. Fails closed: if roles cannot be"
            " resolved, access is denied. System users (used for evaluation, disabled in"
            " production) always have access."
        ),
    )
    always_show_stages: bool = Field(
        default=False,
        description=(
            "If enabled, the stages received from the Deep Research application will always be shown."
            " Otherwise, they will be displayed depending on the conversation debug flag."
        ),
    )
    resume_tool_name: str = Field(
        default="resume_deep_research",
        description=(
            "Name of the internal tool that resumes an in-progress Deep Research session."
        ),
    )
    resume_tool_description: str = Field(
        default=(
            "Resume the active Deep Research session by sending it the answers to its clarifying"
            " questions (answered from the conversation context where you can), the user's"
            " approval of the plan, or the user's requested changes to the query or plan (e.g."
            " steps, sources or scope to add, remove or change). Only Deep Research can change its"
            " query and plan, so never rewrite the query or plan yourself. Deep Research does not see the chat:"
            " resolve the user's references to the earlier conversation, including turns from"
            " before Deep Research mode was turned on, into concrete details (e.g. the exact title"
            " of a publication mentioned earlier). Do not invent answers the user has not provided."
        ),
        description=(
            "Description of the internal tool that resumes an in-progress Deep Research session."
        ),
    )
    resume_stages_config: ResumeStagesConfig = Field(
        default_factory=ResumeStagesConfig,
        description="The stage names of the internal tool that resumes a Deep Research session.",
    )
    query_check: DeepResearchQueryCheckConfig = Field(
        default_factory=DeepResearchQueryCheckConfig,
        description=(
            "The check, run before a new Deep Research session is started, that the user's query"
            " suits Deep Research."
        ),
    )
    report_delivered_message_to_agent: str | None = Field(
        default=None,
        description=(
            "The system message the agent gets right after Deep Research delivers its final report."
            " It is saved with the report's turn, so later turns see it too. If not set or empty, the"
            " default message is used."
        ),
    )

    def get_deployment_id(self) -> str:
        return config_utils.replace_env(self.deployment_id_raw)

    def get_access_claim_value(self) -> str | None:
        if self.access_claim_value_raw is None or not self.access_claim_value_raw.strip():
            return None
        resolved = config_utils.replace_env(self.access_claim_value_raw).strip()
        return resolved or None


class PublicationType(BaseYamlModel):
    name: str = Field(description="The name of the publication type")
    description: str = Field(description="The description of the publication type")


class AvailablePublicationsDetails(BaseToolDetails):
    publication_types: list[PublicationType] = Field(
        description="The list of publication types", default_factory=list
    )


class PlainContentDetails(BaseToolDetails):
    file_path: str = Field(
        default="", description="The path to the file containing the plain content"
    )
    replace_envs: bool = Field(
        default=False,
        description="Whether to replace environment variables in the file content",
    )


class TermDefinitionsDetails(BaseToolDetails):
    limit: int | None = Field(
        default=None, description="The maximum number of term definitions returned by the tool"
    )


class AvailableDatasetsDetails(BaseToolDetails):
    version: AvailableDatasetsVersion = Field(
        default=AvailableDatasetsVersion.short,
        description="The version of the available datasets tool",
    )
    include_indicator_count: bool = Field(
        default=False,
        description="Whether to include the number of indexed indicators per dataset and total.",
    )
    include_metadata_only_datasets: bool = Field(
        default=False,
        description=(
            "Whether to count the channel's metadata-only (discovery, Grade C) datasets in the"
            " dataset and provider totals, with a note that they are not listed and cannot be"
            " queried directly. Takes effect only while the channel's discovery datasets lookup"
            " is enabled, since only that lookup refers users to them."
        ),
    )
    stats_header_format: AvailableDatasetsHeaderFormat = Field(
        default=AvailableDatasetsHeaderFormat.totals,
        description="The format of the statistics header in the tool output.",
    )
    mcp_meta: McpMeta = Field(
        default_factory=McpMeta,
        description=(
            "Audience-specific payloads carried in the MCP result's `_meta`. The client payload"
            " carries each dataset's data explorer and citation links."
        ),
    )


class ListDiscoveryDatasetsDetails(BaseToolDetails):
    page_size: PositiveInt = Field(
        default=25,
        description="How many of the agency's metadata-only datasets one page of the tool lists.",
    )
    csv_attachment_title: str = Field(
        default="{agency} datasets",
        description=(
            "Title of the CSV attachment holding all of the agency's metadata-only datasets."
            " `{agency}` is replaced by the agency's name."
        ),
    )


class OneShotToolDetails(BaseToolDetails):
    system_prompt: str | None = Field(
        default=None,
        description="The system prompt for the one-shot tool.",
    )
    llm_model_config: LLMModelConfig = Field(
        default_factory=LLMModelConfig,
        description="The LLM model configuration for the one-shot tool.",
    )


class DatasetsMetadataLLMConfig(LLMModelConfig):
    deployment: LLMModelsEnum = LLMModelsEnum.GPT_4_1_2025_04_14


class DatasetsMetadataDetails(OneShotToolDetails):
    llm_model_config: DatasetsMetadataLLMConfig = Field(
        default_factory=DatasetsMetadataLLMConfig,
        description="The LLM model configuration for the datasets metadata tool.",
    )


class SdmxQueryAppDetails(BaseToolDetails):
    base_url_raw: str = Field(
        validation_alias=AliasChoices("base_url", "baseUrl"),
        serialization_alias="baseUrl",
        description=(
            "Trusted base URL prefix prepended to every caller-provided path "
            "(e.g. an SDMX query application or proxy passthrough endpoint). The caller "
            "cannot specify a domain, so the tool can only reach this configured host. "
            "Supports $env:{VAR} syntax."
        ),
    )

    def get_base_url(self) -> str:
        return config_utils.replace_env(self.base_url_raw).rstrip("/")

    @model_validator(mode="after")
    def _validate_base_url(self) -> "SdmxQueryAppDetails":
        # Resolve and validate the base URL once at config-load time, so a missing
        # env var or a malformed URL fails fast here instead of on every request.
        try:
            base_url = self.get_base_url()
        except ValueError as e:
            raise ValueError(f"Could not resolve SDMX query app `base_url`: {e}") from e
        if not base_url:
            raise ValueError("SDMX query app `base_url` resolved to an empty value.")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(
                "SDMX query app `base_url` must start with 'http://' or 'https://',"
                f" got {base_url!r}."
            )
        return self


class AvailableTermsDetails(BaseToolDetails):
    include_domain: bool = Field(
        default=False, description="Whether to include the domain of each term in the output"
    )
    include_source: bool = Field(
        default=False, description="Whether to include the source of each term in the output"
    )
