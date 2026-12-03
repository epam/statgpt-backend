"""Lists one agency's discovery datasets (today, the metadata-only Grade C ones), page by page.

The agent gets one page at a time, so a large agency does not flood its context. The user sees the
page as a readable list and gets the agency's whole list as a CSV attachment, once per response
however many pages the agent reads.
"""

import asyncio
import math
import re

import pandas as pd
from pydantic import BaseModel, Field

from statgpt.app.chains.parameters import ChainParameters
from statgpt.app.chains.tools import StatGptTool, ToolArgs
from statgpt.app.schemas import ToolArtifact, ToolMessageState
from statgpt.common.config import logger
from statgpt.common.schemas import (
    ChannelConfig,
    DiscoveryAgencyTotal,
    DiscoveryDatasetListing,
    InvocationSource,
)
from statgpt.common.schemas import ListDiscoveryDatasetsTool as ListDiscoveryDatasetsToolConfig
from statgpt.common.schemas import ToolTypes
from statgpt.common.services.discovery_dataset import normalize_key_part
from statgpt.common.utils import MediaTypes, attachments_storage_factory

CSV_COLUMNS = [field for field in DiscoveryDatasetListing.model_fields if field != "dataset_id"]
"""The descriptive fields without the dataset id: the user follows the URL, not the id."""

CSV_ATTACHED_NOTE = (
    "The user already has all of this agency's metadata-only datasets as an attached CSV file."
    " Refer the user to it, and fetch further pages only if the user needs them listed in the chat."
)

_MAX_FILE_NAME_LENGTH = 32


class ListDiscoveryDatasetsArgs(ToolArgs):
    agency: str = Field(
        description=(
            "The agency (publisher) whose metadata-only datasets to list, named as the other tools"
            " name it."
        )
    )
    page: int = Field(default=1, ge=1, description="The 1-based page of the agency's list.")


class ListDiscoveryDatasetsPage(BaseModel):
    note: str | None = None
    page: int
    page_size: int
    total_datasets: int
    total_pages: int
    datasets: list[DiscoveryDatasetListing]


def agency_not_found_message(agency: str, agencies: list[str]) -> str:
    message = f"No metadata-only datasets were found for agency '{agency}'."
    if not agencies:
        return f"{message} The channel has no metadata-only datasets."
    listed = "\n".join(f"- {name}" for name in agencies)
    return (
        f"{message} Call the tool again with one of the agencies that have metadata-only"
        f" datasets:\n{listed}"
    )


def _markdown_link_text(text: str) -> str:
    return text.replace("[", r"\[").replace("]", r"\]")


def stage_content(agency: str, result: ListDiscoveryDatasetsPage) -> str:
    """The page as the user reads it in the result stage: no JSON, and no note meant for the agent."""
    noun = "dataset" if result.total_datasets == 1 else "datasets"
    heading = (
        f"**{agency}**: page {result.page} of {result.total_pages},"
        f" {result.total_datasets} {noun} in total"
    )
    if not result.datasets:
        return f"{heading}\n\nThis page lists no datasets."
    items = "\n".join(
        f"- [{_markdown_link_text(dataset.name)}]({dataset.url}): {dataset.reference_area};"
        f" {dataset.time_coverage}; {dataset.frequency_coverage}"
        for dataset in result.datasets
    )
    return f"{heading}\n\n{items}"


def _csv_file_name(agency: str) -> str:
    name = re.sub(r"[^\w-]+", "_", agency).strip("_")[:_MAX_FILE_NAME_LENGTH]
    return name or "datasets"


class ListDiscoveryDatasetsTool(
    StatGptTool[ListDiscoveryDatasetsToolConfig], tool_type=ToolTypes.LIST_DISCOVERY_DATASETS
):

    def __init__(
        self, tool_config: ListDiscoveryDatasetsToolConfig, channel_config: ChannelConfig, **kwargs
    ):
        super().__init__(tool_config, channel_config, **kwargs)
        # Response-scoped: the Supreme Agent builds its tools anew for every response
        # (`ToolCaller.from_config`), so these hold the CSVs of the current response only.
        # Keyed by the folded agency, so every spelling the query matches shares one CSV.
        self._csv_locks: dict[str, asyncio.Lock] = {}
        self._attached_csv_agencies: set[str] = set()

    @classmethod
    def get_args_schema(
        cls, tool_config: ListDiscoveryDatasetsToolConfig
    ) -> type[ListDiscoveryDatasetsArgs]:
        return ListDiscoveryDatasetsArgs

    async def _arun(
        self, inputs: dict, agency: str, page: int = 1, **kwargs
    ) -> tuple[str, ToolArtifact]:
        data_service = ChainParameters.get_data_service(inputs)
        target = ChainParameters.get_target(inputs)
        artifact = ToolArtifact(state=ToolMessageState(type=self.tool_type))

        agency_total = await data_service.get_published_discovery_agency_total(agency)
        if agency_total is None:
            agencies = await data_service.get_discovery_dataset_counts()
            response = agency_not_found_message(agency, sorted(agencies, key=str.casefold))
            if target:
                target.append_content(response)
            return response, artifact

        page_size = self._tool_config.details.page_size
        datasets = await data_service.get_published_discovery_datasets(
            agency, offset=(page - 1) * page_size, limit=page_size
        )
        csv_attached = await self._ensure_csv_attached(inputs, agency, agency_total)
        result = ListDiscoveryDatasetsPage(
            note=CSV_ATTACHED_NOTE if csv_attached else None,
            page=page,
            page_size=page_size,
            total_datasets=agency_total.total,
            total_pages=math.ceil(agency_total.total / page_size),
            datasets=datasets,
        )
        response = result.model_dump_json(exclude_none=True)

        if target:
            target.append_content(stage_content(agency_total.agency, result))

        return response, artifact

    async def _ensure_csv_attached(
        self, inputs: dict, agency: str, agency_total: DiscoveryAgencyTotal
    ) -> bool:
        """Attach the agency's CSV unless this response already has it; whether it now has it.

        Concurrent calls for one agency wait on its lock, so only the first loads the full list
        and uploads it. A failed load or upload is logged and left unrecorded, so the next call
        tries again.
        """
        if ChainParameters.get_invocation_source(inputs) is InvocationSource.MCP:
            # An MCP call has no chat response to attach to.
            return False

        key = normalize_key_part(agency)
        async with self._csv_locks.setdefault(key, asyncio.Lock()):
            if key in self._attached_csv_agencies:
                return True
            try:
                await self._attach_csv(inputs, agency, agency_total.agency)
            except Exception:
                logger.exception(f"Failed to attach the metadata-only datasets CSV of {agency!r}")
                return False
            self._attached_csv_agencies.add(key)
            return True

    async def _attach_csv(self, inputs: dict, agency: str, spelling: str) -> None:
        data_service = ChainParameters.get_data_service(inputs)
        auth_context = ChainParameters.get_auth_context(inputs)
        choice = ChainParameters.get_choice(inputs)

        datasets = await data_service.get_published_discovery_datasets(agency)
        frame = pd.DataFrame(
            [dataset.model_dump(include=set(CSV_COLUMNS)) for dataset in datasets],
            columns=CSV_COLUMNS,
        )
        async with attachments_storage_factory(auth_context.api_key) as attachments_storage:
            file = await attachments_storage.put_csv_from_dataframe(_csv_file_name(spelling), frame)

        title = self._tool_config.details.csv_attachment_title.replace("{agency}", spelling)
        choice.add_attachment(type=file.content_type or MediaTypes.CSV, title=title, url=file.url)
