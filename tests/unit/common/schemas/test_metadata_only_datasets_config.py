"""Tests for the metadata-only datasets tool configuration.

The tool lists what only the discovery lookup surfaces in chat, so it must come and go with that
lookup rather than with its own `enabled` flag alone.
"""

from statgpt.common.schemas import (
    ChannelConfig,
    MetadataOnlyDatasetsTool,
    SupremeAgentConfig,
    ToolTypes,
)

_SUPREME_AGENT = {"name": "T", "domain": "D", "terminologyDomain": "T"}

_TOOL_BLOCK = {
    "type": "METADATA_ONLY_DATASETS",
    "name": "metadata_only_datasets",
    "description": "d",
}


def _discovery_block(enabled: bool = True) -> dict[str, object]:
    return {
        "type": "DISCOVERY_DATASETS",
        "name": "discovery_datasets",
        "description": "d",
        "enabled": enabled,
        "details": {
            "applicationId": "generic-rag-app",
            "templates": {"wrapper": "{items}", "item": "- {name}"},
        },
    }


def _config(discovery: dict[str, object] | None) -> ChannelConfig:
    details: dict[str, object] = {
        "supremeAgent": _SUPREME_AGENT,
        "metadataOnlyDatasets": _TOOL_BLOCK,
    }
    if discovery is not None:
        details["discoveryDatasets"] = discovery
    return ChannelConfig.model_validate(details)


def _tool_types(tools: list) -> set[ToolTypes]:
    return {tool.type for tool in tools}


def test_a_minimal_block_gets_the_defaults() -> None:
    tool = MetadataOnlyDatasetsTool.model_validate(_TOOL_BLOCK)

    assert tool.type == ToolTypes.METADATA_ONLY_DATASETS
    assert tool.details.page_size == 25
    assert tool.details.csv_attachment_title == "{agency} datasets"


def test_the_defaults_can_be_overridden() -> None:
    tool = MetadataOnlyDatasetsTool.model_validate(
        {**_TOOL_BLOCK, "details": {"pageSize": 10, "csvAttachmentTitle": "{agency} list"}}
    )

    assert tool.details.page_size == 10
    assert tool.details.csv_attachment_title == "{agency} list"


def test_the_tool_is_offered_while_the_lookup_is_available() -> None:
    config = _config(_discovery_block())

    assert ToolTypes.METADATA_ONLY_DATASETS in _tool_types(config.tools)
    assert ToolTypes.METADATA_ONLY_DATASETS in _tool_types(config.agent_tools)


def test_the_tool_is_withdrawn_without_a_discovery_block() -> None:
    config = _config(None)

    assert ToolTypes.METADATA_ONLY_DATASETS not in _tool_types(config.tools)
    assert ToolTypes.METADATA_ONLY_DATASETS not in _tool_types(config.agent_tools)


def test_the_tool_is_withdrawn_while_the_lookup_is_disabled() -> None:
    config = _config(_discovery_block(enabled=False))

    assert ToolTypes.METADATA_ONLY_DATASETS not in _tool_types(config.tools)
    assert ToolTypes.METADATA_ONLY_DATASETS not in _tool_types(config.agent_tools)


def test_the_agent_iteration_budget_defaults_to_seven() -> None:
    assert SupremeAgentConfig.model_validate(_SUPREME_AGENT).max_agent_iterations == 7


def test_an_explicit_agent_iteration_budget_is_kept() -> None:
    config = SupremeAgentConfig.model_validate({**_SUPREME_AGENT, "maxAgentIterations": 5})

    assert config.max_agent_iterations == 5
