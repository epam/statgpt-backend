"""The published records of one agency, as the List Discovery Datasets tool lists them."""

from collections.abc import AsyncIterator
from uuid import uuid4

import pytest_asyncio
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from statgpt.common import models, schemas
from statgpt.common.services.discovery_dataset import DiscoveryDatasetService

_AGENCY = "Bank of Example (BOE)"


def _record(
    channel_id: int,
    dataset_id: str,
    name: str,
    *,
    agency: str = _AGENCY,
    status: schemas.DiscoveryIndexingStatus = schemas.DiscoveryIndexingStatus.INDEXED,
) -> models.DiscoveryDataset:
    return models.DiscoveryDataset(
        channel_id=channel_id,
        reference_area="Exampleland (EXL)",
        regional_coverage="None",
        agency=agency,
        dataset_id=dataset_id,
        name=name,
        description=f"{name} description.",
        url=f"https://stats.example.org/{dataset_id}",
        time_coverage="From 2000 to 2025",
        frequency_coverage="Annual",
        indicators_coverage=[schemas.DiscoveryIndicator(name="Value", units="units").model_dump()],
        indicators_summary="Value (units)",
        missing_indicators="",
        indexing_status=status,
    )


async def _channel(session: AsyncSession) -> models.Channel:
    config = schemas.ChannelConfig(
        supreme_agent=schemas.SupremeAgentConfig(
            name="Test agent", domain="Statistics", terminology_domain="Statistics"
        ),
    )
    channel = models.Channel(
        title="Discovery listing integration test",
        description="Integration test",
        deployment_id=f"discovery-listing-test-{uuid4()}",
        details=config.model_dump(mode="json", by_alias=True, exclude_none=True),
    )
    session.add(channel)
    await session.flush()
    return channel


@pytest_asyncio.fixture
async def channel_ids(
    async_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[tuple[int, int]]:
    """Two channels: the one listed, and another holding a record of the same agency."""
    engine = async_session_factory.kw["bind"]
    async with async_session_factory() as session:
        channel = await _channel(session)
        other = await _channel(session)
        session.add_all(
            [
                _record(channel.id, "TRD", "Trade"),
                _record(channel.id, "BOP", "balance of payments"),
                _record(
                    channel.id,
                    "PRC",
                    "Prices",
                    agency="bank of example (boe)",
                    status=schemas.DiscoveryIndexingStatus.OUTDATED,
                ),
                _record(channel.id, "NEW", "Awaiting", status=schemas.DiscoveryIndexingStatus.NEW),
                _record(
                    channel.id, "FLD", "Rejected", status=schemas.DiscoveryIndexingStatus.FAILED
                ),
                _record(channel.id, "OTH", "Another agency", agency="Statistics Office (STO)"),
                _record(other.id, "ELS", "Elsewhere"),
            ]
        )
        await session.commit()
        ids = (channel.id, other.id)

    try:
        yield ids
    finally:
        async with async_session_factory() as session:
            await session.execute(delete(models.Channel).where(models.Channel.id.in_(ids)))
            await session.commit()
        await engine.dispose()


async def _listing(
    async_session_factory: async_sessionmaker[AsyncSession], channel_id: int, agency: str
) -> list[schemas.DiscoveryDatasetListing]:
    async with async_session_factory() as session:
        return await DiscoveryDatasetService(session).get_published_by_agency(channel_id, agency)


async def test_lists_the_published_records_ordered_by_name(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    listing = await _listing(async_session_factory, channel_ids[0], _AGENCY)

    assert [item.name for item in listing] == ["balance of payments", "Prices", "Trade"]


async def test_the_agency_is_matched_ignoring_case_and_whitespace(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    listing = await _listing(async_session_factory, channel_ids[0], "  BANK of example   (boe) ")

    assert {item.dataset_id for item in listing} == {"BOP", "PRC", "TRD"}


async def test_each_record_keeps_its_stored_spelling_and_fields(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    listing = await _listing(async_session_factory, channel_ids[0], _AGENCY)
    prices = next(item for item in listing if item.dataset_id == "PRC")

    assert prices == schemas.DiscoveryDatasetListing(
        agency="bank of example (boe)",
        dataset_id="PRC",
        name="Prices",
        description="Prices description.",
        url="https://stats.example.org/PRC",
        reference_area="Exampleland (EXL)",
        regional_coverage="None",
        time_coverage="From 2000 to 2025",
        frequency_coverage="Annual",
    )


async def test_an_agency_without_published_records_lists_nothing(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    assert await _listing(async_session_factory, channel_ids[0], "Unknown agency") == []


async def test_a_page_holds_the_records_at_its_positions(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    async with async_session_factory() as session:
        service = DiscoveryDatasetService(session)
        first = await service.get_published_by_agency(channel_ids[0], _AGENCY, offset=0, limit=2)
        second = await service.get_published_by_agency(channel_ids[0], _AGENCY, offset=2, limit=2)
        beyond = await service.get_published_by_agency(channel_ids[0], _AGENCY, offset=4, limit=2)

    assert [item.name for item in first] == ["balance of payments", "Prices"]
    assert [item.name for item in second] == ["Trade"]
    assert beyond == []


async def test_the_agency_total_counts_the_published_records_under_the_counted_spelling(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    async with async_session_factory() as session:
        service = DiscoveryDatasetService(session)
        total = await service.get_published_agency_total(channel_ids[0], " bank OF example (boe)")
        counts = await service.get_published_counts_by_agency(channel_ids[0])

    assert total is not None
    assert total.total == 3
    assert counts[total.agency] == 3


async def test_an_agency_without_published_records_has_no_total(
    async_session_factory: async_sessionmaker[AsyncSession], channel_ids: tuple[int, int]
) -> None:
    async with async_session_factory() as session:
        service = DiscoveryDatasetService(session)
        assert await service.get_published_agency_total(channel_ids[0], "Unknown agency") is None
