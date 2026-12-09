import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from statgpt.app.chains.datasets_meta.list_discovery_datasets_tool import (
    ListDiscoveryDatasetsArgs,
    ListDiscoveryDatasetsTool,
)
from statgpt.app.config import ChainParametersConfig
from statgpt.common.schemas import DiscoveryAgencyTotal, DiscoveryDatasetListing
from statgpt.common.schemas import ListDiscoveryDatasetsTool as ListDiscoveryDatasetsToolConfig

_AGENCY = "Bank of Example (BOE)"


def _listing(index: int, agency: str = _AGENCY) -> DiscoveryDatasetListing:
    return DiscoveryDatasetListing(
        agency=agency,
        dataset_id=f"DS{index:03}",
        name=f"Dataset {index:03}",
        description=f"Description {index:03}",
        url=f"https://stats.example.org/{index:03}",
        reference_area="Exampleland (EXL)",
        regional_coverage="None",
        time_coverage="From 2000 to 2025",
        frequency_coverage="Annual",
    )


def _listings(count: int, agency: str = _AGENCY) -> list[DiscoveryDatasetListing]:
    return [_listing(index, agency) for index in range(1, count + 1)]


def _inputs(
    datasets: list[DiscoveryDatasetListing] | None = None,
    counts: dict[str, int] | None = None,
) -> dict:
    """Inputs over a fake data service holding `datasets`, the ordered list of one agency."""
    datasets = datasets or []
    total = (
        DiscoveryAgencyTotal(agency=datasets[0].agency, total=len(datasets)) if datasets else None
    )

    data_service = SimpleNamespace(
        get_published_discovery_agency_total=AsyncMock(return_value=total),
        get_published_discovery_datasets=AsyncMock(return_value=datasets),
        get_discovery_dataset_counts=AsyncMock(return_value=counts or {}),
    )
    return {
        ChainParametersConfig.DATA_SERVICE: data_service,
        ChainParametersConfig.CHOICE: MagicMock(),
        ChainParametersConfig.STATE: {},
        ChainParametersConfig.TARGET: MagicMock(),
    }


def _tool() -> ListDiscoveryDatasetsTool:
    config = ListDiscoveryDatasetsToolConfig(
        name="List_Metadata_Only_Datasets", description="Metadata-only datasets."
    )
    return ListDiscoveryDatasetsTool.from_config(config, SimpleNamespace())  # type: ignore[arg-type]


async def _call(tool: ListDiscoveryDatasetsTool, inputs: dict, agency: str = _AGENCY) -> dict:
    content, _ = await tool._arun(inputs=inputs, agency=agency)
    return json.loads(content)


def _stage(inputs: dict) -> str:
    [call] = inputs[ChainParametersConfig.TARGET].append_content.call_args_list
    return call.args[0]


# ~~~~~~~~~~~~~ args ~~~~~~~~~~~~~


def test_the_agency_is_the_only_argument():
    properties = ListDiscoveryDatasetsArgs.model_json_schema()["properties"]

    assert set(properties) - {"inputs"} == {"agency"}


async def test_a_stale_page_argument_is_ignored():
    inputs = _inputs(_listings(30))
    tool_call = {
        "name": "List_Metadata_Only_Datasets",
        "args": {"agency": _AGENCY, "page": 0, "inputs": inputs},
        "id": "call-1",
        "type": "tool_call",
    }

    message = await _tool().ainvoke(tool_call)

    assert len(json.loads(message.content)["datasets"]) == 30
    data_service = inputs[ChainParametersConfig.DATA_SERVICE]
    data_service.get_published_discovery_datasets.assert_awaited_once_with(_AGENCY)


# ~~~~~~~~~~~~~ whole list ~~~~~~~~~~~~~


async def test_the_whole_list_comes_in_one_call():
    inputs = _inputs(_listings(60))

    result = await _call(_tool(), inputs)

    assert result["total_datasets"] == 60
    assert [item["dataset_id"] for item in result["datasets"]] == [
        f"DS{index:03}" for index in range(1, 61)
    ]
    inputs[
        ChainParametersConfig.DATA_SERVICE
    ].get_published_discovery_datasets.assert_awaited_once_with(_AGENCY)


async def test_the_response_has_no_pagination_fields_or_note():
    result = await _call(_tool(), _inputs(_listings(3)))

    assert set(result) == {"total_datasets", "datasets"}


async def test_each_dataset_carries_exactly_the_descriptive_fields():
    result = await _call(_tool(), _inputs(_listings(1)))

    assert set(result["datasets"][0]) == {
        "agency",
        "dataset_id",
        "name",
        "description",
        "url",
        "reference_area",
        "regional_coverage",
        "time_coverage",
        "frequency_coverage",
    }


async def test_the_result_stage_lists_every_dataset_readably():
    inputs = _inputs(_listings(60))

    await _call(_tool(), inputs)

    stage = _stage(inputs)
    assert stage.startswith("**Bank of Example (BOE)**: 60 datasets\n\n")
    assert "page" not in stage.lower()
    assert stage.count("\n- ") == 60
    assert (
        "- [Dataset 001](https://stats.example.org/001): Exampleland (EXL);"
        " From 2000 to 2025; Annual"
    ) in stage
    assert "{" not in stage


async def test_the_result_stage_of_one_dataset_uses_the_singular():
    inputs = _inputs(_listings(1))

    await _call(_tool(), inputs)

    assert _stage(inputs).startswith("**Bank of Example (BOE)**: 1 dataset\n\n")


# ~~~~~~~~~~~~~ unknown agency ~~~~~~~~~~~~~


async def test_an_unknown_agency_lists_the_agencies_with_datasets():
    inputs = _inputs([], counts={"Statistics Office (STO)": 2, "bank of example (BOE)": 3})

    content, _ = await _tool()._arun(inputs=inputs, agency="BOE")

    assert "No metadata-only datasets were found for agency 'BOE'" in content
    assert content.index("- bank of example (BOE)") < content.index("- Statistics Office (STO)")
    assert _stage(inputs) == content


async def test_a_channel_without_published_records_lists_no_agencies():
    inputs = _inputs([], counts={})

    content, _ = await _tool()._arun(inputs=inputs, agency="BOE")

    assert "No metadata-only datasets were found for agency 'BOE'" in content
    assert "The channel has no metadata-only datasets." in content
    assert "\n- " not in content


# ~~~~~~~~~~~~~ no attachment ~~~~~~~~~~~~~


async def test_calls_for_two_agencies_attach_nothing():
    tool = _tool()
    boe = _inputs(_listings(2))
    sto = _inputs(_listings(2, agency="Statistics Office (STO)"))
    # One response, so one choice.
    sto[ChainParametersConfig.CHOICE] = boe[ChainParametersConfig.CHOICE]

    await _call(tool, boe, agency=_AGENCY)
    await _call(tool, sto, agency="Statistics Office (STO)")

    choice = boe[ChainParametersConfig.CHOICE]
    choice.add_attachment.assert_not_called()
