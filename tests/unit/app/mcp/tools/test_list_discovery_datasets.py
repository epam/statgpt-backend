"""The List Discovery Datasets tool over MCP: served by the LangChain-backed default, with the same
whole list as the agent gets."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mcp.types import TextContent

import statgpt.app.chains  # noqa: F401  # registers the LangChain tools
from statgpt.app.mcp.provider import ChannelToolProvider, _build_mcp_inputs
from statgpt.app.mcp.tools import LangChainMcpTool, StatGptMcpTool
from statgpt.common.schemas import ChannelConfig, DiscoveryAgencyTotal, DiscoveryDatasetListing

_TOOL_NAME = "List_Metadata_Only_Datasets"
_AGENCY = "Bank of Example (BOE)"


def _channel_config(lookup_enabled: bool = True) -> ChannelConfig:
    return ChannelConfig.model_validate(
        {
            "supremeAgent": {"name": "T", "domain": "D", "terminologyDomain": "T"},
            "listDiscoveryDatasets": {
                "type": "LIST_DISCOVERY_DATASETS",
                "name": _TOOL_NAME,
                "description": "Lists an agency's metadata-only datasets.",
            },
            "availableDatasets": {
                "type": "AVAILABLE_DATASETS",
                "name": "Available_Datasets",
                "description": "d",
                "details": {"includeMetadataOnlyDatasets": True},
            },
            "discoveryDatasets": {
                "type": "DISCOVERY_DATASETS",
                "name": "discovery_datasets",
                "description": "d",
                "enabled": lookup_enabled,
                "details": {
                    "applicationId": "generic-rag-app",
                    "templates": {"wrapper": "{items}", "item": "- {name}"},
                },
            },
        }
    )


def _listing(index: int) -> DiscoveryDatasetListing:
    return DiscoveryDatasetListing(
        agency=_AGENCY,
        dataset_id=f"DS{index:03}",
        name=f"Dataset {index:03}",
        description="",
        url="",
        reference_area="",
        regional_coverage="",
        time_coverage="",
        frequency_coverage="",
    )


def _data_service(count: int) -> SimpleNamespace:
    return SimpleNamespace(
        get_published_discovery_agency_total=AsyncMock(
            return_value=DiscoveryAgencyTotal(agency=_AGENCY, total=count)
        ),
        get_published_discovery_datasets=AsyncMock(
            return_value=[_listing(index) for index in range(1, count + 1)]
        ),
        get_discovery_dataset_counts=AsyncMock(return_value={_AGENCY: count}),
    )


def _build_provider(channel_config: ChannelConfig, monkeypatch) -> ChannelToolProvider:
    provider = ChannelToolProvider()
    channel_service = SimpleNamespace(channel_config=channel_config, deployment_id="dep")
    monkeypatch.setattr("statgpt.app.mcp.provider.get_http_request", lambda: None)
    monkeypatch.setattr(
        provider,
        "_resolve_context",
        AsyncMock(return_value=(SimpleNamespace(api_key="user-key"), channel_service)),
    )
    return provider


def _mcp_tool(data_service: SimpleNamespace) -> StatGptMcpTool:
    config = _channel_config()
    auth_context = SimpleNamespace(api_key="user-key")
    inputs = _build_mcp_inputs(auth_context, data_service)  # type: ignore[arg-type]
    return StatGptMcpTool.from_config(
        config.list_discovery_datasets, config, inputs, auth_context  # type: ignore[arg-type]
    )


async def test_listed_through_the_langchain_wrapper_while_the_lookup_is_available(monkeypatch):
    tools = await _build_provider(_channel_config(), monkeypatch)._list_tools()

    [tool] = [tool for tool in tools if tool.name == _TOOL_NAME]
    assert isinstance(tool, LangChainMcpTool)
    assert set(tool.parameters["properties"]) == {"agency"}
    assert tool.parameters["required"] == ["agency"]
    assert tool.output_schema is None


async def test_not_listed_while_the_lookup_is_disabled(monkeypatch):
    tools = await _build_provider(_channel_config(lookup_enabled=False), monkeypatch)._list_tools()

    assert _TOOL_NAME not in {tool.name for tool in tools}


async def test_a_call_returns_the_whole_list_as_one_text_block():
    data_service = _data_service(30)

    result = await _mcp_tool(data_service).run({"agency": _AGENCY})

    [block] = result.content
    assert isinstance(block, TextContent)
    listing = json.loads(block.text)
    assert set(listing) == {"total_datasets", "datasets"}
    assert listing["total_datasets"] == 30
    assert len(listing["datasets"]) == 30
    data_service.get_published_discovery_datasets.assert_awaited_once_with(_AGENCY)


async def test_a_stale_page_argument_is_ignored():
    data_service = _data_service(30)

    result = await _mcp_tool(data_service).run({"agency": _AGENCY, "page": 0})

    [block] = result.content
    assert len(json.loads(block.text)["datasets"]) == 30
