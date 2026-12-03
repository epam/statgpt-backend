"""Tests for the List Discovery Datasets tool configuration.

The tool lists what only the discovery lookup surfaces in chat, so it must come and go with that
lookup rather than with its own `enabled` flag alone. The agent names the agency as the Available
Datasets tool does, so a config enabling the tool without that tool naming the agencies is invalid.
"""

import pytest
from pydantic import ValidationError

from statgpt.common.schemas import ChannelConfig, ListDiscoveryDatasetsTool, ToolTypes

_SUPREME_AGENT = {"name": "T", "domain": "D", "terminologyDomain": "T"}

_TOOL_BLOCK = {
    "type": "LIST_DISCOVERY_DATASETS",
    "name": "list_discovery_datasets",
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


def _available_datasets_block(
    enabled: bool = True, include_metadata_only_datasets: bool = True
) -> dict[str, object]:
    return {
        "type": "AVAILABLE_DATASETS",
        "name": "available_datasets",
        "description": "d",
        "enabled": enabled,
        "details": {"includeMetadataOnlyDatasets": include_metadata_only_datasets},
    }


_UNSET: dict[str, object] = {}


def _config(
    discovery: dict[str, object] | None = _UNSET,
    available_datasets: dict[str, object] | None = _UNSET,
    tool: dict[str, object] = _TOOL_BLOCK,
) -> ChannelConfig:
    if discovery is _UNSET:
        discovery = _discovery_block()
    if available_datasets is _UNSET:
        available_datasets = _available_datasets_block()
    details: dict[str, object] = {"supremeAgent": _SUPREME_AGENT, "listDiscoveryDatasets": tool}
    if discovery is not None:
        details["discoveryDatasets"] = discovery
    if available_datasets is not None:
        details["availableDatasets"] = available_datasets
    return ChannelConfig.model_validate(details)


def _tool_types(tools: list) -> set[ToolTypes]:
    return {tool.type for tool in tools}


def test_a_minimal_block_gets_the_defaults() -> None:
    tool = ListDiscoveryDatasetsTool.model_validate(_TOOL_BLOCK)

    assert tool.type == ToolTypes.LIST_DISCOVERY_DATASETS
    assert tool.details.page_size == 25
    assert tool.details.csv_attachment_title == "{agency} datasets"


def test_the_defaults_can_be_overridden() -> None:
    tool = ListDiscoveryDatasetsTool.model_validate(
        {**_TOOL_BLOCK, "details": {"pageSize": 10, "csvAttachmentTitle": "{agency} list"}}
    )

    assert tool.details.page_size == 10
    assert tool.details.csv_attachment_title == "{agency} list"


def test_the_tool_is_offered_while_the_lookup_is_available() -> None:
    config = _config()

    assert ToolTypes.LIST_DISCOVERY_DATASETS in _tool_types(config.tools)
    assert ToolTypes.LIST_DISCOVERY_DATASETS in _tool_types(config.agent_tools)


def test_the_tool_is_withdrawn_without_a_discovery_block() -> None:
    config = _config(None)

    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.tools)
    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.agent_tools)


def test_the_tool_is_withdrawn_while_the_lookup_is_disabled() -> None:
    config = _config(_discovery_block(enabled=False))

    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.tools)
    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.agent_tools)


def test_the_tool_requires_available_datasets_to_name_the_agencies() -> None:
    with pytest.raises(ValidationError) as error:
        _config(available_datasets=_available_datasets_block(include_metadata_only_datasets=False))

    message = str(error.value)
    assert "list_discovery_datasets" in message
    assert "available_datasets" in message
    assert "include_metadata_only_datasets" in message


@pytest.mark.parametrize(
    "available_datasets",
    [None, _available_datasets_block(enabled=False)],
    ids=["missing", "disabled"],
)
def test_the_tool_requires_an_enabled_available_datasets_tool(
    available_datasets: dict[str, object] | None,
) -> None:
    with pytest.raises(ValidationError, match="list_discovery_datasets"):
        _config(available_datasets=available_datasets)


def test_a_disabled_tool_is_not_checked() -> None:
    config = _config(
        available_datasets=_available_datasets_block(include_metadata_only_datasets=False),
        tool={**_TOOL_BLOCK, "enabled": False},
    )

    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.tools)


def test_a_valid_pairing_with_the_lookup_disabled_is_accepted_and_the_tool_left_out() -> None:
    config = _config(discovery=_discovery_block(enabled=False))

    assert ToolTypes.LIST_DISCOVERY_DATASETS not in _tool_types(config.tools)
