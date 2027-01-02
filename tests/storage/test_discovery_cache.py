"""The discovery cache under concurrent writers: two lookups of one key may end together."""

import asyncio
from datetime import timedelta

from app.storage.store import Store


async def test_one_key_stored_by_several_at_once(store: Store) -> None:
    await asyncio.gather(*(store.cache_put("p", "k", {"n": i}) for i in range(8)))
    kept = await store.cache_get("p", "k", max_age=timedelta(hours=1))
    assert kept is not None and kept["n"] in range(8)


async def test_a_later_answer_replaces_the_stored_one(store: Store) -> None:
    await store.cache_put("p", "k", {"n": 1})
    await store.cache_put("p", "k", {"n": 2})
    assert await store.cache_get("p", "k", max_age=timedelta(hours=1)) == {"n": 2}
