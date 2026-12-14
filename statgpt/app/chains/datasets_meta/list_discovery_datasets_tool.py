"""Lists one agency's discovery datasets (today, the metadata-only Grade C ones) in one call.

The agent gets the agency's whole list, and the user sees it as a readable list in the result
stage.
"""

from pydantic import BaseModel, Field

from statgpt.app.chains.parameters import ChainParameters
from statgpt.app.chains.tools import StatGptTool, ToolArgs
from statgpt.app.schemas import ToolArtifact, ToolMessageState
from statgpt.common.schemas import DiscoveryDatasetListing
from statgpt.common.schemas import ListDiscoveryDatasetsTool as ListDiscoveryDatasetsToolConfig
from statgpt.common.schemas import ToolTypes


class ListDiscoveryDatasetsArgs(ToolArgs):
    agency: str = Field(
        description=(
            "The agency (publisher) whose metadata-only datasets to list, named as the other tools"
            " name it."
        )
    )


class ListDiscoveryDatasetsResult(BaseModel):
    total_datasets: int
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


def stage_content(agency: str, result: ListDiscoveryDatasetsResult) -> str:
    """The list as the user reads it in the result stage, not as JSON."""
    noun = "dataset" if result.total_datasets == 1 else "datasets"
    heading = f"**{agency}**: {result.total_datasets} {noun}"
    items = "\n".join(
        f"- [{_markdown_link_text(dataset.name)}]({dataset.url}): {dataset.reference_area};"
        f" {dataset.time_coverage}; {dataset.frequency_coverage}"
        for dataset in result.datasets
    )
    return f"{heading}\n\n{items}"


class ListDiscoveryDatasetsTool(
    StatGptTool[ListDiscoveryDatasetsToolConfig], tool_type=ToolTypes.LIST_DISCOVERY_DATASETS
):

    @classmethod
    def get_args_schema(
        cls, tool_config: ListDiscoveryDatasetsToolConfig
    ) -> type[ListDiscoveryDatasetsArgs]:
        return ListDiscoveryDatasetsArgs

    async def _arun(self, inputs: dict, agency: str, **kwargs) -> tuple[str, ToolArtifact]:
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

        datasets = await data_service.get_published_discovery_datasets(agency)
        result = ListDiscoveryDatasetsResult(total_datasets=agency_total.total, datasets=datasets)
        response = result.model_dump_json()

        if target:
            target.append_content(stage_content(agency_total.agency, result))

        return response, artifact
