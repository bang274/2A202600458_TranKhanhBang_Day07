from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3, metadata_filter: dict | None = None) -> str:
        if metadata_filter:
            results = self.store.search_with_filter(question, top_k=top_k, metadata_filter=metadata_filter)
        else:
            results = self.store.search(question, top_k=top_k)
        
        context_parts = []
        seen_parent_ids = set()
        i=0
        for res in results:
            i+=1
            parent_id = res['metadata'].get('parent_id')
            parent_content = res['metadata'].get('parent_content')
            
            if parent_id and parent_content:
                if parent_id in seen_parent_ids:
                    continue
                content = parent_content
                seen_parent_ids.add(parent_id)
            else:
                content = res['content']
            context_parts.append(f"Source {len(context_parts) + 1}:\n{content}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""You are a helpful assistant answering a question based on the provided context.
If the answer is not in the context, say you don't know based on the context.

Context:
{context}

Question: {question}

Answer:"""
        
        return self.llm_fn(prompt)
