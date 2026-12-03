"""Unit tests for the ChannelServiceFacade methods of the List Discovery Datasets tool."""

from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from statgpt.app.services.chat_facade import ChannelServiceFacade
from statgpt.common.schemas import DiscoveryAgencyTotal, DiscoveryDatasetListing

_CHANNEL_ID = 42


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


def _facade() -> ChannelServiceFacade:
    channel = MagicMock()
    channel.id = _CHANNEL_ID
    return ChannelServiceFacade(channel=channel)


@contextmanager
def _patched_service(service: MagicMock) -> Iterator[tuple[MagicMock, MagicMock]]:
    session = MagicMock()

    @asynccontextmanager
    async def fake_session_cm():
        yield session

    with (
        patch(
            "statgpt.app.services.chat_facade.get_readonly_session_context_manager",
            fake_session_cm,
        ),
        patch(
            "statgpt.app.services.chat_facade.DiscoveryDatasetService", return_value=service
        ) as service_cls,
    ):
        yield service_cls, session


async def test_lists_a_page_through_the_discovery_service_with_the_channel_id() -> None:
    listing = [_listing("BOP"), _listing("TRD")]
    service = MagicMock()
    service.get_published_by_agency = AsyncMock(return_value=listing)

    with _patched_service(service) as (service_cls, session):
        result = await _facade().get_published_discovery_datasets("boe", offset=25, limit=25)

    assert result == listing
    service_cls.assert_called_once_with(session, session_lock=None)
    service.get_published_by_agency.assert_awaited_once_with(
        _CHANNEL_ID, "boe", offset=25, limit=25
    )


async def test_lists_the_whole_list_by_default() -> None:
    service = MagicMock()
    service.get_published_by_agency = AsyncMock(return_value=[])

    with _patched_service(service):
        await _facade().get_published_discovery_datasets("boe")

    service.get_published_by_agency.assert_awaited_once_with(
        _CHANNEL_ID, "boe", offset=0, limit=None
    )


async def test_counts_the_agency_through_the_discovery_service_with_the_channel_id() -> None:
    total = DiscoveryAgencyTotal(agency="Bank of Example (BOE)", total=60)
    service = MagicMock()
    service.get_published_agency_total = AsyncMock(return_value=total)

    with _patched_service(service) as (service_cls, session):
        result = await _facade().get_published_discovery_agency_total("boe")

    assert result == total
    service_cls.assert_called_once_with(session, session_lock=None)
    service.get_published_agency_total.assert_awaited_once_with(_CHANNEL_ID, "boe")
