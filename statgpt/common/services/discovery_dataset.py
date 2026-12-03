import asyncio
from collections.abc import Iterable

from sqlalchemy import ColumnElement, Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from statgpt.common import models, schemas
from statgpt.common.services.base import DbServiceBase
from statgpt.common.utils import normalize_whitespace

RecordKey = tuple[str, str]
"""The natural key of a record within its channel: folded (agency, dataset_id)."""


def normalize_key_part(value: str) -> str:
    """Fold one half of the natural key the way the database's generated column does.

    ``.lower()``, never ``.casefold()``: the generated `agency_key` / `dataset_id_key`
    columns hold what PostgreSQL's ``lower()`` produced, and ``casefold()`` is more
    aggressive (``'ß'`` -> ``'ss'``), so it would miss rows the database considers matches.

    Whitespace is normalized first, because that is what the write path stored: a value
    only stripped at the ends would not match a stored one whose internal runs were
    collapsed.
    """
    return normalize_whitespace(value).lower()


def record_key(agency: str, dataset_id: str) -> RecordKey:
    """Build the key the database compares on."""
    return normalize_key_part(agency), normalize_key_part(dataset_id)


StatsRow = tuple[schemas.DiscoveryValidationStatus, schemas.DiscoveryIndexingStatus, str, int]
"""One row of the grouped count query: (validation status, indexing status, agency, count)."""


def fold_stats(rows: Iterable[StatsRow]) -> schemas.DiscoveryDatasetStats:
    """Fold grouped counts into the breakdowns, seeded with every status at zero.

    Kept out of the service so the folding can be exercised without a session.

    Agencies cannot be seeded - the values are open-ended - so they are collected as they
    arrive and then ordered by count, largest first, ties broken by name: a caller
    rendering a picker gets a stable list without sorting it again.
    """
    stats = schemas.DiscoveryDatasetStats(
        by_validation_status={status: 0 for status in schemas.DiscoveryValidationStatus},
        by_indexing_status={status: 0 for status in schemas.DiscoveryIndexingStatus},
    )
    by_agency: dict[str, int] = {}
    for validation_status, indexing_status, agency, count in rows:
        stats.total += count
        stats.by_validation_status[validation_status] += count
        stats.by_indexing_status[indexing_status] += count
        by_agency[agency] = by_agency.get(agency, 0) + count

    stats.by_agency = dict(sorted(by_agency.items(), key=lambda item: (-item[1], item[0])))
    return stats


class DiscoveryDatasetService(DbServiceBase):
    """Read access to the discovery dataset records of a channel.

    Lives in `common` because the read side is shared: the chat application needs the
    same records the admin portal writes, and `common` cannot import from `admin`. Nothing
    here raises on a missing record - the caller decides what an absent id means.
    """

    def __init__(self, session: AsyncSession, session_lock: asyncio.Lock | None = None) -> None:
        super().__init__(session, session_lock)

    @staticmethod
    def _filters(
        channel_id: int,
        validation_status: schemas.DiscoveryValidationStatus | None = None,
        indexing_status: schemas.DiscoveryIndexingStatus | None = None,
        agency: str | None = None,
    ) -> list[ColumnElement[bool]]:
        clauses: list[ColumnElement[bool]] = [models.DiscoveryDataset.channel_id == channel_id]
        if validation_status is not None:
            clauses.append(models.DiscoveryDataset.validation_status == validation_status)
        if indexing_status is not None:
            clauses.append(models.DiscoveryDataset.indexing_status == indexing_status)
        if agency is not None:
            # Matched through the generated key, and folded by the same helper the write
            # path uses, so the filter is case- and whitespace-insensitive in exactly the
            # way the natural key is.
            clauses.append(models.DiscoveryDataset.agency_key == normalize_key_part(agency))
        return clauses

    @staticmethod
    def _published() -> ColumnElement[bool]:
        """Records the discovery index holds.

        `OUTDATED` records count too: their indexed document is stale, but still searchable.
        """
        return models.DiscoveryDataset.indexing_status.in_(
            (schemas.DiscoveryIndexingStatus.INDEXED, schemas.DiscoveryIndexingStatus.OUTDATED)
        )

    def _select_by_channel(
        self,
        channel_id: int,
        validation_status: schemas.DiscoveryValidationStatus | None = None,
        indexing_status: schemas.DiscoveryIndexingStatus | None = None,
        agency: str | None = None,
    ) -> Select[tuple[models.DiscoveryDataset]]:
        return select(models.DiscoveryDataset).where(
            *self._filters(channel_id, validation_status, indexing_status, agency)
        )

    async def get_records_count(
        self,
        channel_id: int,
        validation_status: schemas.DiscoveryValidationStatus | None = None,
        indexing_status: schemas.DiscoveryIndexingStatus | None = None,
        agency: str | None = None,
    ) -> int:
        query = (
            select(func.count("*"))
            .select_from(models.DiscoveryDataset)
            .where(*self._filters(channel_id, validation_status, indexing_status, agency))
        )
        async with self._lock_session() as session:
            return (await session.execute(query)).scalar_one()

    async def get_stats(self, channel_id: int) -> schemas.DiscoveryDatasetStats:
        """Count the channel's records per validation status, indexing status and agency.

        One grouped query rather than a count per status: the caller wants the whole
        breakdown, and the alternative is a round trip per enum member.

        Agencies are grouped by the generated `agency_key`, and one stored spelling per key
        is reported, so every agency in the result is a value the `agency` filter matches -
        which is the point of publishing them.
        """
        query = (
            select(
                models.DiscoveryDataset.validation_status,
                models.DiscoveryDataset.indexing_status,
                func.min(models.DiscoveryDataset.agency),
                func.count("*"),
            )
            .where(*self._filters(channel_id))
            .group_by(
                models.DiscoveryDataset.validation_status,
                models.DiscoveryDataset.indexing_status,
                models.DiscoveryDataset.agency_key,
            )
        )
        async with self._lock_session() as session:
            rows = (await session.execute(query)).tuples().all()
        return fold_stats(rows)

    async def get_published_counts_by_agency(self, channel_id: int) -> dict[str, int]:
        """Count the channel's records the discovery index holds, per agency.

        Agencies are grouped by the generated `agency_key`, with one stored spelling reported
        per key, as `get_stats` does.
        """
        query = (
            select(func.min(models.DiscoveryDataset.agency), func.count("*"))
            .where(*self._filters(channel_id), self._published())
            .group_by(models.DiscoveryDataset.agency_key)
        )
        async with self._lock_session() as session:
            rows = (await session.execute(query)).tuples().all()
        return dict(rows)

    async def get_published_agency_total(
        self, channel_id: int, agency: str
    ) -> schemas.DiscoveryAgencyTotal | None:
        """Count the agency's records the discovery index holds; None when it has none.

        The agency is matched like the `agency` filter, ignoring case and whitespace. The
        spelling is chosen as `get_published_counts_by_agency` chooses it, so callers report the
        agency the way the Available Datasets tool does.
        """
        query = select(func.min(models.DiscoveryDataset.agency), func.count("*")).where(
            *self._filters(channel_id, agency=agency), self._published()
        )
        async with self._lock_session() as session:
            spelling, total = (await session.execute(query)).tuples().one()
        if not total:
            return None
        return schemas.DiscoveryAgencyTotal(agency=spelling, total=total)

    async def get_published_by_agency(
        self, channel_id: int, agency: str, *, offset: int = 0, limit: int | None = None
    ) -> list[schemas.DiscoveryDatasetListing]:
        """The descriptive fields of the agency's records the discovery index holds.

        The agency is matched like the `agency` filter, ignoring case and whitespace. Ordered by
        name, then dataset id, both ignoring case: unique within an agency, so a caller paging
        through the list with `offset` and `limit` neither repeats nor skips a record. Without a
        `limit`, the whole list from `offset` on.

        Selects only the listed columns: the indicator list and the summarization's LLM answers
        can outweigh the rest of a row many times over.
        """
        columns = [
            getattr(models.DiscoveryDataset, field)
            for field in schemas.DiscoveryDatasetListing.model_fields
        ]
        query = (
            select(*columns)
            .where(*self._filters(channel_id, agency=agency), self._published())
            .order_by(
                func.lower(models.DiscoveryDataset.name), models.DiscoveryDataset.dataset_id_key
            )
            .offset(offset)
            .limit(limit)
        )
        async with self._lock_session() as session:
            rows = (await session.execute(query)).mappings().all()
        return [schemas.DiscoveryDatasetListing.model_validate(row) for row in rows]

    async def get_record_models_by_channel(
        self,
        channel_id: int,
        limit: int | None,
        offset: int,
        validation_status: schemas.DiscoveryValidationStatus | None = None,
        indexing_status: schemas.DiscoveryIndexingStatus | None = None,
        agency: str | None = None,
    ) -> list[models.DiscoveryDataset]:
        query = (
            self._select_by_channel(channel_id, validation_status, indexing_status, agency)
            .order_by(models.DiscoveryDataset.id)
            .limit(limit)
            .offset(offset)
        )
        async with self._lock_session() as session:
            q_result = await session.execute(query)
        return list(q_result.scalars().all())

    async def get_record_schemas_by_channel(
        self,
        channel_id: int,
        limit: int | None,
        offset: int,
        validation_status: schemas.DiscoveryValidationStatus | None = None,
        indexing_status: schemas.DiscoveryIndexingStatus | None = None,
        agency: str | None = None,
        *,
        include_summary_calls: bool = False,
    ) -> list[schemas.DiscoveryDataset]:
        records = await self.get_record_models_by_channel(
            channel_id, limit, offset, validation_status, indexing_status, agency
        )
        return [
            self._serialize(item, include_summary_calls=include_summary_calls) for item in records
        ]

    async def get_record_models_by_ids(self, item_ids: list[int]) -> list[models.DiscoveryDataset]:
        query = select(models.DiscoveryDataset).where(models.DiscoveryDataset.id.in_(item_ids))
        async with self._lock_session() as session:
            q_result = await session.execute(query)
        return list(q_result.scalars().all())

    async def get_record_models_by_channel_and_ids(
        self, channel_id: int, item_ids: Iterable[int]
    ) -> list[models.DiscoveryDataset]:
        """The channel's records among `item_ids`, ordered by id.

        An id that is not a record of this channel is left out, not reported: the caller
        decides what a missing id means.
        """
        query = (
            self._select_by_channel(channel_id)
            .where(models.DiscoveryDataset.id.in_(list(item_ids)))
            .order_by(models.DiscoveryDataset.id)
        )
        async with self._lock_session() as session:
            q_result = await session.execute(query)
        return list(q_result.scalars().all())

    async def get_record_model_by_id(self, item_id: int) -> models.DiscoveryDataset | None:
        async with self._lock_session() as session:
            return await session.get(models.DiscoveryDataset, item_id)

    @staticmethod
    def _serialize(
        item: models.DiscoveryDataset, *, include_summary_calls: bool = False
    ) -> schemas.DiscoveryDataset:
        """`include_summary_calls` keeps the summarization's LLM answers, left out by default:
        they can outweigh the rest of the record many times over."""
        record = schemas.DiscoveryDataset.model_validate(item, from_attributes=True)
        if include_summary_calls:
            return record
        return record.model_copy(
            update={"indicators_summary_calls": None, "indicators_summary_failed_calls": None}
        )
