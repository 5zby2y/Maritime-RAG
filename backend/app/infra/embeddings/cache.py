"""SQLite cache keyed by the exact model identity and input text."""

import sqlite3
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..storage import sha256_text


class VectorCache:
    """Persistent, namespaced cache. Each successful batch is resumable."""

    def __init__(self, path: Path, namespace: str, dimension: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "namespace TEXT, text_hash TEXT, dim INTEGER, data BLOB, "
            "PRIMARY KEY(namespace,text_hash))"
        )
        self.namespace = namespace
        self.dimension = dimension

    def _decode(self, dimension, data) -> np.ndarray | None:
        if (
            dimension != self.dimension
            or not isinstance(data, bytes)
            or len(data) != self.dimension * 4
        ):
            return None
        vector = np.frombuffer(data, dtype="<f4").copy()
        if (
            not np.all(np.isfinite(vector))
            or not 0.99 < float(np.linalg.norm(vector)) < 1.01
        ):
            return None
        return vector

    def get_many(self, texts: Iterable[str]) -> dict[str, np.ndarray]:
        digests = {sha256_text(text): text for text in texts}
        keys = list(digests)
        result = {}
        for start in range(0, len(keys), 900):
            group = keys[start : start + 900]
            placeholders = ",".join("?" for _ in group)
            rows = self.connection.execute(
                f"SELECT text_hash,dim,data FROM vectors WHERE namespace=? AND text_hash IN ({placeholders})",
                [self.namespace, *group],
            )
            for digest, dimension, data in rows:
                vector = self._decode(dimension, data)
                if vector is not None:
                    result[digests[digest]] = vector
        return result

    def put_many(self, items: Iterable[tuple[str, np.ndarray]]) -> None:
        self.connection.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
            (
                (
                    self.namespace,
                    sha256_text(text),
                    self.dimension,
                    np.asarray(vector, dtype="<f4").tobytes(),
                )
                for text, vector in items
            ),
        )

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
