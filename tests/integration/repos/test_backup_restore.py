"""``scripts/backup.py`` then ``scripts/restore.py``: what search serves after a restore.

The catalog is a real Postgres, the vector store an in-memory list of rows.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from services.storage.catalog_searcher import CatalogSearcher
from services.storage.vector_store_searcher import _dict_to_chunk
from sqlalchemy import create_engine

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
OLD = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
NEW = OLD + timedelta(microseconds=1)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chunk(text: str, indexed_at: datetime, task_id: str | None = None, file_id: str = "f", **metadata) -> dict:
    row = {"_id": 1, "partition": "p", "file_id": file_id, "text": text, "indexed_at": indexed_at.isoformat()}
    row.update(metadata)
    return row if task_id is None else {**row, "_openrag_indexing_task_id": task_id}


class _Deployment:
    def __init__(self, store, rdb_config, monkeypatch, tmp_path):
        self.store = store
        self.chunks: list[dict] = []
        self.path = tmp_path / "backup.openrag"
        self._monkeypatch = monkeypatch
        monkeypatch.syspath_prepend(str(_SCRIPTS))
        self._backup, self._restore = _load_script("backup"), _load_script("restore")

        rdb = rdb_config
        # The scripts derive the database name from the collection's.
        url = f"postgresql://{rdb.user}:{rdb.password}@{rdb.host}:{rdb.port}/{rdb.database}"
        for script in (self._backup, self._restore):
            monkeypatch.setattr(script, "create_engine", lambda _: create_engine(url))
        vectordb = SimpleNamespace(host="milvus", port=19530, collection_name="c")
        monkeypatch.setattr("core.config.load_config", lambda: SimpleNamespace(rdb=rdb, vectordb=vectordb))
        monkeypatch.setattr(self._backup.connections, "connect", lambda *args, **kwargs: None)
        monkeypatch.setattr(self._backup, "Collection", lambda _: self)
        monkeypatch.setattr(self._restore, "MilvusClient", lambda uri: self)

    # What the scripts call on Milvus.
    def load(self):
        pass

    def close(self):
        pass

    def query_iterator(self, batch_size, output_fields):
        batches = [[dict(row) for row in self.chunks], []]
        return SimpleNamespace(next=lambda: batches.pop(0))

    def insert(self, collection_name, data):
        self.chunks.extend(data)
        return {"insert_count": len(data)}

    async def add_file(self, indexed_at: datetime, file_id: str = "f", file_metadata: dict | None = None):
        await self.store.pool.execute(
            "INSERT INTO partitions (partition, created_at) VALUES ('p', now()) ON CONFLICT DO NOTHING"
        )
        await self.store.pool.execute(
            "INSERT INTO files (file_id, partition_name, file_metadata, indexed_at) VALUES ($1, 'p', $2::json, $3)",
            file_id,
            file_metadata or {},
            indexed_at,
        )

    def _run(self, script, *args: str):
        self._monkeypatch.setattr(sys, "argv", ["script", *args])
        assert not script.main()

    def back_up(self):
        self._run(self._backup, "--output", str(self.path))

    def drop_indexed_at_from_the_backup(self):
        """Rewrite the backup as the releases that didn't export the column wrote it."""
        rdb, vdb = self.path.read_text().split("vdb\n")
        lines = []
        for line in rdb.splitlines():
            if line.startswith("{"):
                line = json.dumps({key: value for key, value in json.loads(line).items() if key != "indexed_at"})
            lines.append(line + "\n")
        self.path.write_text("".join(lines) + "vdb\n" + vdb)

    async def restore(self, *args: str):
        await self.store.pool.execute("TRUNCATE partitions, files, users RESTART IDENTITY CASCADE")
        await self.store.pool.execute(
            "INSERT INTO users (display_name, is_admin, created_at) VALUES ('admin', true, now())"
        )
        self.chunks.clear()
        self._run(self._restore, *args, str(self.path))

    async def indexed_at(self, file_id: str = "f") -> datetime | None:
        return await self.store.pool.fetchval("SELECT indexed_at FROM files WHERE file_id = $1", file_id)

    async def search(self) -> list[str]:
        inner = AsyncMock()
        inner.search.return_value = [_dict_to_chunk(row) for row in self.chunks]
        found = await CatalogSearcher(inner, self.store.document_repo).search("q", ["p"], top_k=10)
        return [chunk.text for chunk in found]


@pytest.fixture
def deployment(postgres_store, test_rdb_config, monkeypatch, tmp_path):
    return _Deployment(postgres_store, test_rdb_config, monkeypatch, tmp_path)


@pytest.mark.parametrize("current, served", [(OLD, "old"), (NEW, "new")])
async def test_a_restored_file_serves_the_version_it_did(deployment, current, served):
    # Either version can be the current one: a failed cleanup leaves the older
    # chunks, an interrupted replace the newer ones.
    await deployment.add_file(current)
    deployment.chunks = [_chunk("old", OLD, "task-1"), _chunk("new", NEW, "task-2")]
    assert await deployment.search() == [served]

    deployment.back_up()
    await deployment.restore()

    assert await deployment.indexed_at() == current
    assert await deployment.search() == [served]


async def test_the_catalog_time_is_exported_over_the_one_in_the_metadata(deployment):
    # A copy records its own in its metadata.
    await deployment.add_file(NEW, file_metadata={"indexed_at": OLD.isoformat()})

    deployment.back_up()
    await deployment.restore()

    assert await deployment.indexed_at() == NEW


@pytest.mark.parametrize("current, served", [(OLD, "old"), (NEW, "new")])
@pytest.mark.parametrize("key", ["object_key", "source"])
async def test_a_backup_without_the_catalog_time_takes_the_version_of_the_catalog_upload(
    deployment, key, current, served
):
    await deployment.add_file(current, file_metadata={key: f"uploads/{served}"})
    deployment.chunks = [
        _chunk("old", OLD, "task-1", **{key: "uploads/old"}),
        _chunk("new", NEW, "task-2", **{key: "uploads/new"}),
    ]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()

    await deployment.restore()

    assert await deployment.indexed_at() == current
    assert await deployment.search() == [served]


async def test_a_backup_without_the_catalog_time_compares_object_keys_before_sources(deployment):
    # Chunks of a CSV or Excel file have its name as their source.
    await deployment.add_file(OLD, file_metadata={"object_key": "uploads/old", "source": "/data/old"})
    deployment.chunks = [
        _chunk("old", OLD, "task-1", object_key="uploads/old", source="t.csv"),
        _chunk("new", NEW, "task-2", object_key="uploads/new", source="t.csv"),
    ]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()

    await deployment.restore()

    assert await deployment.search() == ["old"]


async def test_a_backup_without_the_catalog_time_leaves_an_interrupted_replace_of_unmarked_chunks_hidden(deployment):
    await deployment.add_file(OLD, file_metadata={"source": "/data/old"})
    deployment.chunks = [_chunk("old", OLD, source="/data/old"), _chunk("new", NEW, "task-2", source="/data/new")]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()

    await deployment.restore()

    assert await deployment.search() == ["old"]


async def test_a_backup_without_the_catalog_time_or_upload_takes_the_newest_marked_chunks(deployment, capsys):
    # CSV and Excel chunks written before the object key: their source is the file's name.
    unmarked = NEW + timedelta(days=1)
    await deployment.add_file(NEW, file_metadata={"source": "/data/new"})
    await deployment.add_file(OLD, file_id="g")
    deployment.chunks = [
        _chunk("new", NEW, "task-2", source="t.csv"),
        _chunk("old", OLD, "task-1", source="t.csv"),
        _chunk("unmarked", unmarked, source="t.csv"),
        _chunk("other file", OLD, "task-3", file_id="g"),
    ]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()

    await deployment.restore()

    assert await deployment.indexed_at() == NEW
    assert await deployment.indexed_at("g") == OLD
    warnings = [line for line in capsys.readouterr().err.splitlines() if "none names the upload" in line]
    assert len(warnings) == 1 and "File f of partition p" in warnings[0]
    assert await deployment.search() == ["new", "unmarked", "other file"]


async def test_a_backup_without_the_catalog_time_restores_files_without_marked_chunks(deployment):
    # Search serves unmarked chunks whatever the catalog time. Taking it from
    # them could make the orphan sweep see the others as a replaced version.
    await deployment.add_file(NEW)
    await deployment.add_file(NEW, file_id="empty")
    deployment.chunks = [_chunk("first", OLD), _chunk("second", NEW)]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()
    before = datetime.now(UTC) - timedelta(minutes=1)

    await deployment.restore()

    assert await deployment.indexed_at() > before
    assert await deployment.indexed_at("empty") > before
    assert await deployment.search() == ["first", "second"]


async def test_a_dry_run_writes_nothing(deployment):
    await deployment.add_file(OLD)
    deployment.chunks = [_chunk("text", OLD, "task-1")]
    deployment.back_up()
    deployment.drop_indexed_at_from_the_backup()

    await deployment.restore("--dry-run")

    assert await deployment.indexed_at() is None
    assert deployment.chunks == []
