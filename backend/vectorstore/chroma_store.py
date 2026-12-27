"""ChromaDB adapter (local, persistent).

Uses a ``PersistentClient`` writing to ``chroma_dir``. The collection is configured for
cosine space; since we always supply our own embeddings (from the local embedding
model), Chroma's built-in embedding function is never invoked.

Cosine *distance* returned by Chroma is converted to a *similarity* score in [0, 1] so
callers get a consistent "higher is better" contract.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.exceptions import VectorStoreError
from core.logging import get_logger
from embeddings.base import Vector
from models.chunks import Chunk, ChunkMetadata
from models.retrieval import SearchResult
from vectorstore.base import MetadataFilter, VectorStore

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

log = get_logger("vectorstore.chroma")


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: Path | str, collection_name: str) -> None:
        self._persist_dir = str(persist_dir)
        self._collection_name = collection_name
        self._client: ClientAPI | None = None
        self._collection: Collection | None = None
        # Lazy init runs in worker threads (ingestion/retrieval go through
        # ``anyio.to_thread.run_sync``); serialize it so concurrent first-time callers
        # don't race to create two PersistentClients on the same path.
        self._init_lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------------

    def _get_collection(self) -> Collection:
        if self._collection is not None:
            return self._collection
        with self._init_lock:
            if self._collection is not None:  # another thread initialized while we waited
                return self._collection
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                self._client = chromadb.PersistentClient(
                    path=self._persist_dir,
                    settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
                )
                self._collection = self._client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"},
                    embedding_function=None,  # we always provide embeddings ourselves
                )
                log.info("chroma.ready", path=self._persist_dir, collection=self._collection_name)
            except Exception as exc:
                raise VectorStoreError(
                    "Failed to initialize ChromaDB.",
                    details={"reason": str(exc)},
                ) from exc
        return self._collection

    # -- writes -------------------------------------------------------------------

    def add(self, chunks: list[Chunk], embeddings: list[Vector]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                "Chunk/embedding count mismatch.",
                details={"chunks": len(chunks), "embeddings": len(embeddings)},
            )
        collection = self._get_collection()
        try:
            collection.upsert(
                ids=[c.id for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[c.metadata.as_store_dict() for c in chunks],
            )
            log.info("chroma.upsert", count=len(chunks))
        except Exception as exc:
            raise VectorStoreError(
                "Failed to write vectors to ChromaDB.", details={"reason": str(exc)}
            ) from exc
        finally:
            self._touch()

    def delete_document(self, document_id: str) -> int:
        collection = self._get_collection()
        try:
            existing = collection.get(where={"document_id": document_id}, include=[])
            ids = existing.get("ids", []) or []
            if ids:
                collection.delete(ids=ids)
            log.info("chroma.delete_document", document_id=document_id, removed=len(ids))
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete document vectors.",
                details={"document_id": document_id, "reason": str(exc)},
            ) from exc
        finally:
            self._touch()

    def reset(self) -> None:
        self._get_collection()  # ensure the client is initialized
        try:
            assert self._client is not None
            self._client.delete_collection(self._collection_name)
            self._collection = None
            self._get_collection()  # recreate empty
            log.warning("chroma.reset", collection=self._collection_name)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to reset collection.", details={"reason": str(exc)}
            ) from exc
        finally:
            self._touch()

    # -- reads --------------------------------------------------------------------

    def query(
        self,
        embedding: Vector,
        *,
        top_k: int,
        where: MetadataFilter | None = None,
    ) -> list[SearchResult]:
        collection = self._get_collection()
        try:
            raw: Any = collection.query(
                query_embeddings=[embedding],
                n_results=max(1, top_k),
                where=where or None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                "Vector similarity query failed.", details={"reason": str(exc)}
            ) from exc
        return self._to_results(raw)

    def all_records(self) -> list[SearchResult]:
        collection = self._get_collection()
        try:
            raw: Any = collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise VectorStoreError(
                "Failed to enumerate stored chunks.", details={"reason": str(exc)}
            ) from exc
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        results: list[SearchResult] = []
        for id_, text, meta in zip(ids, documents, metadatas, strict=True):
            results.append(
                SearchResult(
                    id=id_,
                    text=text or "",
                    score=0.0,
                    metadata=ChunkMetadata.model_validate(meta),
                )
            )
        return results

    def count(self) -> int:
        try:
            return self._get_collection().count()
        except Exception as exc:
            raise VectorStoreError(
                "Failed to count vectors.", details={"reason": str(exc)}
            ) from exc

    def count_by_document(self, document_id: str) -> int:
        collection = self._get_collection()
        try:
            result = collection.get(where={"document_id": document_id}, include=[])
            return len(result.get("ids", []) or [])
        except Exception as exc:
            raise VectorStoreError(
                "Failed to count document vectors.",
                details={"document_id": document_id, "reason": str(exc)},
            ) from exc

    def health(self) -> tuple[bool, str]:
        try:
            count = self.count()
            return True, f"chroma ok ({count} vectors)"
        except Exception as exc:
            return False, str(exc)

    # -- helpers ------------------------------------------------------------------

    @staticmethod
    def _to_results(raw: dict[str, Any]) -> list[SearchResult]:
        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for id_, text, meta, distance in zip(ids, documents, metadatas, distances, strict=True):
            # cosine distance ∈ [0, 2]; similarity = 1 - distance, clamped to [0, 1].
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            results.append(
                SearchResult(
                    id=id_,
                    text=text or "",
                    score=similarity,
                    metadata=ChunkMetadata.model_validate(meta),
                )
            )
        return results
