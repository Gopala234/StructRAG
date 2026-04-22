import pandas as pd
import os
from qdrant_client import QdrantClient, models

def main():
    parquet_path = "../data/processed/semantic_structural_corpus_MINERU.parquet"
    if not os.path.exists(parquet_path):
        print(f"File not found: {parquet_path}")
        return

    # 1. Initialize the Qdrant Client (Persistent Local Storage)
    client = QdrantClient(path="../data/qdrant_db")

    # 2. Configure the Dual-Embedding Models (FastEmbed)
    print("📥 Initializing Embedding Models...")
    client.set_model("BAAI/bge-small-en-v1.5") 
    client.set_sparse_model("Qdrant/bm25")

    # 3. Load the Gold Standard Corpus
    print("📄 Loading Parquet file...")
    df = pd.read_parquet(parquet_path)

    # 4. Prepare data for Qdrant
    docs = df["page_content"].tolist()
    metadatas = df.drop(columns=["page_content"]).to_dict(orient="records")

    # 5. Ingest and Embed
    print(f"🚀 Embedding and Ingesting {len(docs)} chunks. This will take a few minutes...")
    client.add(
        collection_name="structrag_hybrid",
        documents=docs,
        metadata=metadatas,
        batch_size=64,  
        parallel=4      # Safely utilizes 4 CPU cores on Windows now
    )

    # 6. Create Payload Indexes (The Metadata Speed Boost)
    print("⚡ Creating Payload Indexes for lightning-fast filtering...")
    client.create_payload_index("structrag_hybrid", "category", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index("structrag_hybrid", "type", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index("structrag_hybrid", "identifier", models.PayloadSchemaType.KEYWORD)

    print("✅ Hybrid Database successfully built and saved to './qdrant_db'!")

# This protects the script from Windows multiprocessing collisions
if __name__ == "__main__":
    main()