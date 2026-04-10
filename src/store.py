from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Supports both a simple in-memory list and ChromaDB.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
        persist_directory: str | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False

        try:
            import chromadb
            import uuid
            if persist_directory:
                self._client = chromadb.PersistentClient(path=persist_directory)
            else:
                # Use EphemeralClient for in-memory if available, else Client
                if hasattr(chromadb, "EphemeralClient"):
                    self._client = chromadb.EphemeralClient()
                else:
                    self._client = chromadb.Client()
            
            # For non-persistent stores, we want a truly fresh collection to pass tests
            if not persist_directory:
                # Add a unique suffix for isolation if it's a generic name like "test"
                actual_name = f"{collection_name}_{uuid.uuid4().hex[:8]}"
            else:
                actual_name = collection_name
                
            self._collection = self._client.get_or_create_collection(name=actual_name)
            self._use_chroma = True
        except (ImportError, Exception):
            # Fallback to in-memory
            self._store: list[dict[str, Any]] = []
            self._next_index = 0

    def add_documents(self, docs: list[Document]) -> None:
        """Embed each document's content and store it."""
        if self._use_chroma:
            ids = []
            embeddings = []
            metadatas = []
            contents = []
            
            import uuid
            for doc in docs:
                emb = self._embedding_fn(doc.content)
                # Use a unique internal ID to avoid collisions and allow same-doc chunks
                # while preserving the logical doc.id in metadata for filtering/deletion.
                ids.append(f"{doc.id}_{uuid.uuid4().hex}")
                embeddings.append(emb)
                # Store parent content and other metadata
                meta = doc.metadata.copy()
                meta["doc_id"] = doc.id
                metadatas.append(meta)
                contents.append(doc.content)
            
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=contents
            )
        else:
            for doc in docs:
                embedding = self._embedding_fn(doc.content)
                metadata = doc.metadata.copy()
                metadata["doc_id"] = doc.id
                record = {
                    "id": doc.id,
                    "embedding": embedding,
                    "content": doc.content,
                    "metadata": metadata
                }
                self._store.append(record)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Find the top_k most similar documents to query."""
        if self._use_chroma:
            query_emb = self._embedding_fn(query)
            results = self._collection.query(
                query_embeddings=[query_emb],
                n_results=top_k
            )
            
            # Format to match our internal representation
            formatted = []
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i] if results["distances"] else 0.0
                })
            return formatted
        else:
            query_emb = self._embedding_fn(query)
            scored = []
            for r in self._store:
                score = _dot(query_emb, r["embedding"])
                scored.append({**r, "score": score})
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:top_k]

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """Search with optional metadata pre-filtering."""
        if self._use_chroma:
            query_emb = self._embedding_fn(query)
            # Chroma uses 'where' for metadata filtering
            results = self._collection.query(
                query_embeddings=[query_emb],
                n_results=top_k,
                where=metadata_filter
            )
            formatted = []
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i] if results["distances"] else 0.0
                })
            return formatted
        else:
            if not metadata_filter:
                return self.search(query, top_k)
            
            filtered = []
            for r in self._store:
                if all(r["metadata"].get(k) == v for k, v in metadata_filter.items()):
                    filtered.append(r)
            
            query_emb = self._embedding_fn(query)
            scored = []
            for r in filtered:
                score = _dot(query_emb, r["embedding"])
                scored.append({**r, "score": score})
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:top_k]

    def delete_document(self, doc_id: str) -> bool:
        """Remove all chunks belonging to a document."""
        if self._use_chroma:
            count_before = self._collection.count()
            self._collection.delete(where={"doc_id": doc_id})
            return self._collection.count() < count_before
        else:
            count_before = len(self._store)
            self._store = [r for r in self._store if r["metadata"].get("doc_id") != doc_id]
            return len(self._store) < count_before
