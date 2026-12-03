import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from pydantic import ValidationError

from statgpt.app.chains.datasets_meta import list_discovery_datasets_tool as tool_module
from statgpt.app.chains.datasets_meta.list_discovery_datasets_tool import (
    CSV_ATTACHED_NOTE,
    CSV_COLUMNS,
    ListDiscoveryDatasetsArgs,
    ListDiscoveryDatasetsTool,
)
from statgpt.app.chains.supreme_agent import ToolCaller
from statgpt.app.config import ChainParametersConfig
from statgpt.common.schemas import (
    ChannelConfig,
    DiscoveryAgencyTotal,
    DiscoveryDatasetListing,
    InvocationSource,
)
from statgpt.common.schemas import ListDiscoveryDatasetsTool as ListDiscoveryDatasetsToolConfig
from statgpt.common.schemas.tool_details import ListDiscoveryDatasetsDetails

_AGENCY = "Bank of Example (BOE)"
_CSV_URL = "files/bucket/Bank_of_Example_BOE.csv"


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


class _Storage:
    """Records the uploads; `failures` makes that many first uploads raise."""

    def __init__(self, failures: int = 0) -> None:
        self.frames: list[pd.DataFrame] = []
        self.names: list[str] = []
        self._failures = failures

    async def put_csv_from_dataframe(self, name: str, dataframe: pd.DataFrame) -> SimpleNamespace:
        # Yields, so concurrent calls genuinely interleave while one upload is in flight.
        await asyncio.sleep(0)
        if self._failures:
            self._failures -= 1
            raise RuntimeError("upload rejected")
        self.names.append(name)
        self.frames.append(dataframe)
        return SimpleNamespace(url=_CSV_URL, content_type="text/csv")


@pytest.fixture
def storage() -> _Storage:
    return _Storage()


@pytest.fixture(autouse=True)
def _patched_storage(request: pytest.FixtureRequest, storage: _Storage):
    @asynccontextmanager
    async def factory(api_key: str):
        assert api_key == "user-key"
        yield storage

    with patch.object(tool_module, "attachments_storage_factory", factory):
        yield


def _inputs(
    datasets: list[DiscoveryDatasetListing] | None = None,
    counts: dict[str, int] | None = None,
    source: InvocationSource = InvocationSource.AGENT,
    spelling: str | None = None,
) -> dict:
    """Inputs over a fake data service holding `datasets`, the ordered list of one agency."""
    datasets = datasets or []
    total = (
        DiscoveryAgencyTotal(agency=spelling or datasets[0].agency, total=len(datasets))
        if datasets
        else None
    )

    async def list_datasets(
        agency: str, *, offset: int = 0, limit: int | None = None
    ) -> list[DiscoveryDatasetListing]:
        return datasets[offset:] if limit is None else datasets[offset : offset + limit]

    data_service = SimpleNamespace(
        get_published_discovery_agency_total=AsyncMock(return_value=total),
        get_published_discovery_datasets=AsyncMock(side_effect=list_datasets),
        get_discovery_dataset_counts=AsyncMock(return_value=counts or {}),
    )
    return {
        ChainParametersConfig.DATA_SERVICE: data_service,
        ChainParametersConfig.AUTH_CONTEXT: SimpleNamespace(api_key="user-key"),
        ChainParametersConfig.CHOICE: MagicMock(),
        ChainParametersConfig.STATE: {},
        ChainParametersConfig.TARGET: MagicMock(),
        ChainParametersConfig.INVOCATION_SOURCE: source,
    }


def _tool(**details: object) -> ListDiscoveryDatasetsTool:
    config = ListDiscoveryDatasetsToolConfig(
        name="List_Metadata_Only_Datasets",
        description="Metadata-only datasets.",
        details=ListDiscoveryDatasetsDetails(**details),
    )
    return ListDiscoveryDatasetsTool.from_config(config, SimpleNamespace())  # type: ignore[arg-type]


async def _call(
    tool: ListDiscoveryDatasetsTool, inputs: dict, agency: str = _AGENCY, page: int = 1
) -> dict:
    content, _ = await tool._arun(inputs=inputs, agency=agency, page=page)
    return json.loads(content)


def _attachments(inputs: dict) -> list:
    return inputs[ChainParametersConfig.CHOICE].add_attachment.call_args_list


def _list_calls(inputs: dict) -> list:
    return inputs[
        ChainParametersConfig.DATA_SERVICE
    ].get_published_discovery_datasets.await_args_list


def _full_list_calls(inputs: dict) -> list:
    return [call for call in _list_calls(inputs) if call.kwargs.get("limit") is None]


# ~~~~~~~~~~~~~ args ~~~~~~~~~~~~~


def test_the_page_defaults_to_the_first():
    assert ListDiscoveryDatasetsArgs(inputs={}, agency=_AGENCY).page == 1


def test_a_page_below_one_is_rejected():
    with pytest.raises(ValidationError, match="page"):
        ListDiscoveryDatasetsArgs(inputs={}, agency=_AGENCY, page=0)


async def test_a_page_below_one_is_rejected_before_the_tool_runs():
    inputs = _inputs(_listings(3))
    tool_call = {
        "name": "List_Metadata_Only_Datasets",
        "args": {"agency": _AGENCY, "page": 0, "inputs": inputs},
        "id": "call-1",
        "type": "tool_call",
    }

    with pytest.raises(ValidationError, match="page"):
        await _tool().ainvoke(tool_call)
    data_service = inputs[ChainParametersConfig.DATA_SERVICE]
    data_service.get_published_discovery_agency_total.assert_not_awaited()
    data_service.get_published_discovery_datasets.assert_not_awaited()


# ~~~~~~~~~~~~~ pages ~~~~~~~~~~~~~


async def test_only_the_requested_page_is_read():
    inputs = _inputs(_listings(60), source=InvocationSource.MCP)

    await _call(_tool(page_size=25), inputs, page=3)

    [call] = _list_calls(inputs)
    assert call.args == (_AGENCY,)
    assert call.kwargs == {"offset": 50, "limit": 25}


async def test_a_page_lists_its_slice_of_the_ordered_list():
    result = await _call(_tool(page_size=25), _inputs(_listings(60)), page=3)

    assert [item["dataset_id"] for item in result["datasets"]] == [
        f"DS{index:03}" for index in range(51, 61)
    ]
    assert result["page"] == 3
    assert result["page_size"] == 25


async def test_the_totals_round_the_pages_up():
    result = await _call(_tool(page_size=25), _inputs(_listings(60)))

    assert result["total_datasets"] == 60
    assert result["total_pages"] == 3


async def test_a_page_beyond_the_last_is_empty_with_the_same_totals():
    result = await _call(_tool(page_size=25), _inputs(_listings(60)), page=4)

    assert result["datasets"] == []
    assert result["total_datasets"] == 60
    assert result["total_pages"] == 3


async def test_the_default_page_size_is_twenty_five():
    result = await _call(_tool(), _inputs(_listings(30)))

    assert len(result["datasets"]) == 25
    assert result["page_size"] == 25
    assert result["total_pages"] == 2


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


async def test_the_result_stage_lists_the_page_readably():
    inputs = _inputs(_listings(60))

    await _call(_tool(page_size=25), inputs, page=1)

    [call] = inputs[ChainParametersConfig.TARGET].append_content.call_args_list
    stage = call.args[0]
    assert stage.startswith("**Bank of Example (BOE)**: page 1 of 3, 60 datasets in total\n\n")
    assert stage.count("\n- ") == 25
    assert (
        "- [Dataset 001](https://stats.example.org/001): Exampleland (EXL);"
        " From 2000 to 2025; Annual"
    ) in stage
    assert "{" not in stage
    assert CSV_ATTACHED_NOTE not in stage


async def test_the_result_stage_of_a_page_beyond_the_last_says_it_is_empty():
    inputs = _inputs(_listings(3))

    await _call(_tool(page_size=25), inputs, page=2)

    [call] = inputs[ChainParametersConfig.TARGET].append_content.call_args_list
    assert call.args[0] == (
        "**Bank of Example (BOE)**: page 2 of 1, 3 datasets in total\n\nThis page lists no datasets."
    )


# ~~~~~~~~~~~~~ unknown agency ~~~~~~~~~~~~~


async def test_an_unknown_agency_lists_the_agencies_with_datasets(storage: _Storage):
    inputs = _inputs([], counts={"Statistics Office (STO)": 2, "bank of example (BOE)": 3})

    content, _ = await _tool()._arun(inputs=inputs, agency="BOE", page=1)

    assert "No metadata-only datasets were found for agency 'BOE'" in content
    assert content.index("- bank of example (BOE)") < content.index("- Statistics Office (STO)")
    assert storage.frames == []
    assert _attachments(inputs) == []


async def test_a_channel_without_published_records_lists_no_agencies(storage: _Storage):
    inputs = _inputs([], counts={})

    content, _ = await _tool()._arun(inputs=inputs, agency="BOE", page=1)

    assert "No metadata-only datasets were found for agency 'BOE'" in content
    assert "The channel has no metadata-only datasets." in content
    assert "\n- " not in content
    assert storage.frames == []


# ~~~~~~~~~~~~~ CSV attachment ~~~~~~~~~~~~~


async def test_the_csv_holds_every_page_without_the_dataset_id(storage: _Storage):
    inputs = _inputs(_listings(60))

    result = await _call(_tool(page_size=25), inputs)

    assert len(result["datasets"]) == 25
    [frame] = storage.frames
    assert len(frame) == 60
    assert list(frame.columns) == CSV_COLUMNS
    assert CSV_COLUMNS == [
        "agency",
        "name",
        "description",
        "url",
        "reference_area",
        "regional_coverage",
        "time_coverage",
        "frequency_coverage",
    ]
    assert frame["name"].tolist() == [f"Dataset {index:03}" for index in range(1, 61)]


async def test_the_csv_is_attached_under_the_default_title(storage: _Storage):
    inputs = _inputs(_listings(3))

    await _call(_tool(), inputs)

    inputs[ChainParametersConfig.CHOICE].add_attachment.assert_called_once_with(
        type="text/csv", title="Bank of Example (BOE) datasets", url=_CSV_URL
    )
    assert storage.names == ["Bank_of_Example_BOE"]


async def test_the_csv_is_titled_with_the_counted_spelling():
    inputs = _inputs(_listings(3, agency="bank of example (boe)"), spelling=_AGENCY)

    await _call(_tool(), inputs, agency=" bank of example (boe) ")

    assert _attachments(inputs)[0].kwargs["title"] == "Bank of Example (BOE) datasets"


async def test_the_csv_title_is_configurable():
    inputs = _inputs(_listings(3))

    await _call(_tool(csv_attachment_title="Datasets of {agency} {page}"), inputs)

    assert _attachments(inputs)[0].kwargs["title"] == "Datasets of Bank of Example (BOE) {page}"


async def test_the_agent_is_told_the_csv_is_attached():
    result = await _call(_tool(), _inputs(_listings(3)))

    assert result["note"] == CSV_ATTACHED_NOTE
    assert next(iter(result)) == "note"


async def test_an_mcp_call_uploads_nothing_and_has_no_note(storage: _Storage):
    inputs = _inputs(_listings(30), source=InvocationSource.MCP)

    result = await _call(_tool(), inputs)

    assert "note" not in result
    assert len(result["datasets"]) == 25
    assert storage.frames == []
    assert _attachments(inputs) == []
    assert _full_list_calls(inputs) == []


# ~~~~~~~~~~~~~ one CSV per agency per response ~~~~~~~~~~~~~


async def test_paging_through_the_list_attaches_one_csv(storage: _Storage):
    tool, inputs = _tool(page_size=25), _inputs(_listings(60))

    first = await _call(tool, inputs, page=1)
    second = await _call(tool, inputs, page=2)

    assert len(storage.frames) == 1
    assert len(_attachments(inputs)) == 1
    assert len(_full_list_calls(inputs)) == 1
    assert first["note"] == second["note"] == CSV_ATTACHED_NOTE


async def test_concurrent_calls_attach_one_csv(storage: _Storage):
    tool, inputs = _tool(page_size=25), _inputs(_listings(60))

    results = await asyncio.gather(_call(tool, inputs, page=1), _call(tool, inputs, page=2))

    assert len(storage.frames) == 1
    assert len(_attachments(inputs)) == 1
    assert len(_full_list_calls(inputs)) == 1
    assert all(result["note"] == CSV_ATTACHED_NOTE for result in results)


async def test_two_agencies_attach_a_csv_each(storage: _Storage):
    tool = _tool()
    boe = _inputs(_listings(2))
    sto = _inputs(_listings(2, agency="Statistics Office (STO)"))
    # One response, so one choice.
    sto[ChainParametersConfig.CHOICE] = boe[ChainParametersConfig.CHOICE]

    await _call(tool, boe, agency=_AGENCY)
    await _call(tool, sto, agency="Statistics Office (STO)")

    titles = [attachment.kwargs["title"] for attachment in _attachments(boe)]
    assert titles == ["Bank of Example (BOE) datasets", "Statistics Office (STO) datasets"]


async def test_two_spellings_of_one_agency_attach_one_csv(storage: _Storage):
    tool, inputs = _tool(), _inputs(_listings(2))

    await _call(tool, inputs, agency=_AGENCY)
    await _call(tool, inputs, agency="  bank of example   (boe) ")

    assert len(storage.frames) == 1
    assert len(_attachments(inputs)) == 1


async def test_a_failed_upload_is_retried_by_the_next_call(storage: _Storage):
    storage._failures = 1
    tool, inputs = _tool(page_size=25), _inputs(_listings(60))

    failed = await _call(tool, inputs, page=1)

    assert "note" not in failed
    assert len(failed["datasets"]) == 25
    assert failed["total_pages"] == 3
    assert _attachments(inputs) == []

    retried = await _call(tool, inputs, page=2)

    assert retried["note"] == CSV_ATTACHED_NOTE
    assert len(storage.frames) == 1
    assert len(_attachments(inputs)) == 1


def test_every_response_gets_new_tool_instances():
    """The CSV bookkeeping lives on the tool instance, so it is response-scoped only while the
    Supreme Agent builds its tools anew for every response."""
    config = ChannelConfig.model_validate(
        {
            "supremeAgent": {"name": "T", "domain": "D", "terminologyDomain": "T"},
            "listDiscoveryDatasets": {
                "type": "LIST_DISCOVERY_DATASETS",
                "name": "List_Metadata_Only_Datasets",
                "description": "d",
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
                "details": {
                    "applicationId": "generic-rag-app",
                    "templates": {"wrapper": "{items}", "item": "- {name}"},
                },
            },
        }
    )

    def metadata_only_tool(caller: ToolCaller) -> ListDiscoveryDatasetsTool:
        [tool] = [t for t in caller.tools if isinstance(t, ListDiscoveryDatasetsTool)]
        return tool

    first = metadata_only_tool(ToolCaller.from_config(config))
    second = metadata_only_tool(ToolCaller.from_config(config))

    assert first is not second
