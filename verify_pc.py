import sys
import os

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.models import Document
from src.chunking import RecursiveChunker, ParentChildChunker
from src.store import EmbeddingStore
from src.agent import KnowledgeBaseAgent

def main():
    print("=== Small-to-Big (Parent-Child) Verification ===\n")

    # 1. Setup Data
    text = """
    The Great Wall of China is a series of fortifications that were built across the historical northern borders of ancient Chinese states and Imperial China as protection against various nomadic groups from the Eurasian Steppe. Several walls were built from as early as the 7th century BC, with selective stretches later joined by Qin Shi Huang (220–206 BC), the first emperor of China. Little of the Qin wall remains. Later on, many successive dynasties built and maintained multiple stretches of border walls. The most well-known sections of the wall were built by the Ming dynasty (1368–1644).

    Apart from defense, other purposes of the Great Wall have included border controls, allowing the imposition of duties on goods transported along the Silk Road, regulation or encouragement of trade and the control of immigration and emigration. Furthermore, the defensive characteristics of the Great Wall were enhanced by the construction of watchtowers, troop barracks, garrison stations, signaling capabilities through the means of smoke or fire, and the fact that the path of the Great Wall also served as a transportation corridor.
    """

    # 2. Setup Chunker
    # Large parents, small children
    parent_chunker = RecursiveChunker(chunk_size=600)
    child_chunker = RecursiveChunker(chunk_size=150)
    pc_chunker = ParentChildChunker(parent_chunker, child_chunker)

    # 3. Chunk and Store
    docs = pc_chunker.chunk_to_docs(text, "great_wall")
    print(f"Created {len(docs)} child chunks with parent references.")
    
    store = EmbeddingStore()
    store.add_documents(docs)

    # 4. Setup Agent with a capture function for the prompt
    captured_prompt = []
    def mock_llm(prompt):
        captured_prompt.append(prompt)
        return "Thinking..."

    agent = KnowledgeBaseAgent(store, mock_llm)

    # 5. Run Query
    question = "What dynasty built the most famous sections?"
    print(f"\nQuestion: {question}")
    agent.answer(question)

    if captured_prompt:
        prompt = captured_prompt[0]
        print("\n--- Captured Prompt Content ---")
        print(prompt)
        
        # Verify
        if "Ming dynasty" in prompt and "Silk Road" in prompt:
            print("\n✅ VERIFIED: The prompt contains the full parent context (defense + trade info), not just the small snippet about Ming dynasty.")
        else:
            print("\n❌ FAILED: The prompt doesn't seem to contain the full parent context.")
    else:
        print("\n❌ FAILED: No prompt captured.")

if __name__ == "__main__":
    main()
