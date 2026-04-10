import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.models import Document
from src.embeddings import LocalEmbedder
from src.store import EmbeddingStore
from src.agent import KnowledgeBaseAgent
from src.chunking import (
    FixedSizeChunker, 
    SentenceChunker, 
    RecursiveChunker, 
    ParentChildChunker
)

def get_kimi_response(prompt: str) -> str:
    """Calls moonshotai/kimi-k2-instruct-0905 via Groq with token limit handling."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "[Error: GROQ_API_KEY not found in environment]"

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key
    )
    
    try:
        response = client.chat.completions.create(
            model="moonshotai/kimi-k2-instruct-0905",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[Error calling LLM: {str(e)}]"

def get_chunker(strategy: str = "parent-child"):
    """Factory function to return a chunker instance based on strategy name."""
    strategy = strategy.lower().strip()
    if strategy == "fixed":
        return FixedSizeChunker(chunk_size=500, overlap=50)
    elif strategy == "sentence":
        return SentenceChunker(max_sentences_per_chunk=3)
    elif strategy == "recursive":
        return RecursiveChunker(chunk_size=500)
    elif strategy == "parent-child":
        parent = RecursiveChunker(chunk_size=1000)
        child = RecursiveChunker(chunk_size=300)
        return ParentChildChunker(parent, child)
    else:
        print(f"Unknown strategy '{strategy}', defaulting to 'parent-child'")
        return get_chunker("parent-child")

def ingest_documents(store: EmbeddingStore, chunker, data_dir: Path):
    """Unified document ingestion that handles different chunker interfaces."""
    if not data_dir.exists():
        print(f"Warning: '{data_dir}' directory not found.")
        return

    all_docs = []
    for file_path in data_dir.glob("*.*"):
        if file_path.suffix in [".txt", ".md"]:
            content = file_path.read_text(encoding="utf-8")
            
            # Determine category
            category = "general"
            if any(k in file_path.name.lower() for k in ["vector", "rag", "index"]):
                category = "technical"
            
            # Use appropriate chunking method
            if isinstance(chunker, ParentChildChunker):
                docs = chunker.chunk_to_docs(content, doc_id=file_path.stem)
            else:
                chunks = chunker.chunk(content)
                docs = [
                    Document(
                        id=f"{file_path.stem}_{i}",
                        content=chunk,
                        metadata={}
                    ) for i, chunk in enumerate(chunks)
                ]
            
            # Propagate common metadata
            for doc in docs:
                doc.metadata["source"] = file_path.name
                doc.metadata["category"] = category
            
            all_docs.extend(docs)
    
    print(f"Indexing {len(all_docs)} documents into ChromaDB...")
    store.add_documents(all_docs)

def main():
    load_dotenv()
    
    # Allow strategy selection via command line, default to parent-child
    strategy = sys.argv[1] if len(sys.argv) > 1 else "parent-child"
    
    print(f"=== System Initialization (Strategy: {strategy}) ===")
    
    # 1. Setup Models
    embedder = LocalEmbedder(model_name="all-MiniLM-L12-v2")
    chunker = get_chunker(strategy)
    
    # 2. Setup Store
    store = EmbeddingStore(
        collection_name=f"benchmark_{strategy.replace('-', '_')}",
        embedding_fn=embedder,
        persist_directory="./chroma_db"
    )
    
    # 3. Index Data
    ingest_documents(store, chunker, Path("Data_"))

    # 4. Setup Agent
    agent = KnowledgeBaseAgent(store, get_kimi_response)

    # 5. Execute Queries
    queries = [
        {"q": "What makes jammed enemies different?", "filter": None},
        {"q": "Which large language models and vector databases were shortlisted for this project?", "filter": {"category": "technical"}},
        {"q": "What kind of model is the bling-phi-3 model?", "filter": None},
        {"q": "What are the ways of grouping UI elements together?", "filter": None},
        {"q": "What are the four steps to become more impact-focused?", "filter": None},
        {"q": "What is the recommended way to index text for question-answering?", "filter": None}
    ]

    print(f"\n=== Running Benchmark ({strategy}) ===\n")
    for i, item in enumerate(queries, 1):
        q = item["q"]
        f = item["filter"]
        print(f"Query {i}: {q}")
        if f: print(f"Filter: {f}")
        
        # Adjust top_k and prompt strategy based on TPM limits
        top_k = 3
        answer = agent.answer(q, top_k=top_k, metadata_filter=f)
        print(f"Answer:\n{answer}\n")
        print("-" * 50 + "\n")

if __name__ == "__main__":
    main()
