"""Unit tests for ChannelServiceFacade.get_published_discovery_datasets."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from statgpt.app.services.chat_facade import ChannelServiceFacade
from statgpt.common.schemas import DiscoveryDatasetListing


def _listing(dataset_id: str) -> DiscoveryDatasetListing:
    return DiscoveryDatasetListing(
        agency="Bank of Example (BOE)",
        dataset_id=dataset_id,
        name=dataset_id,
        description="",
        url="",
        reference_area="",
        regional_coverage="",
        time_coverage="",
        frequency_coverage="",
    )


async def test_delegates_to_the_discovery_service_with_the_channel_id() -> None:
    listing = [_listing("BOP"), _listing("TRD")]
    service = MagicMock()
    service.get_published_by_agency = AsyncMock(return_value=listing)
    session = MagicMock()

    @asynccontextmanager
    async def fake_session_cm():
        yield session

    channel = MagicMock()
    channel.id = 42
    facade = ChannelServiceFacade(channel=channel)

    with (
        patch(
            "statgpt.app.services.chat_facade.get_readonly_session_context_manager",
            fake_session_cm,
        ),
        patch(
            "statgpt.app.services.chat_facade.DiscoveryDatasetService", return_value=service
        ) as service_cls,
    ):
        result = await facade.get_published_discovery_datasets("boe")

    assert result == listing
    service_cls.assert_called_once_with(session, session_lock=None)
    service.get_published_by_agency.assert_awaited_once_with(42, "boe")
