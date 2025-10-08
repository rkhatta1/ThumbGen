import os
import vertexai

# LlamaIndex and ChromaDB imports
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Import the HuggingFaceEmbedding class
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from dotenv import load_dotenv
import huggingface_hub

# Import Gemini LLM from LlamaIndex
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

# --- 1. CONFIGURE YOUR PROJECT & EMBEDDING MODEL ---
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = "us-central1"
vertexai.init(project=PROJECT_ID, location=LOCATION)

hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise ValueError("HF_TOKEN not found in .env file. Please add it.")
huggingface_hub.login(token=hf_token)

# Set the LOCAL embedding model
print("Initializing local embedding model (google/embeddinggemma-300m)...")
Settings.embed_model = HuggingFaceEmbedding(model_name="google/embeddinggemma-300m")

# Set Gemini 2.0 Flash as the default LLM
print("Setting Gemini 2.0 Flash as the default LLM...")
# Get the Google API key from environment
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

Settings.llm = GoogleGenAI(model="gemini-2.0-flash", api_key=google_api_key)
print("✅ Setup complete! Using local Gemma for embeddings and Gemini 2.0 Flash for queries.")


# --- 2. RAG PIPELINE LOGIC (Now much simpler) ---
PERSIST_DIR = "./chroma_db_gemma_simple"

def create_and_store_index():
    print("Creating a new vector index from pre-processed JSON metadata...")
    
    # --- CHANGE: Point the reader to our new 'metadata' directory ---
    # It will automatically read all the .json files.
    documents = SimpleDirectoryReader("metadata").load_data()
    print(f"Loaded {len(documents)} metadata files.")

    db = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_collection = db.get_or_create_collection("thumbnail_styles_gemma_simple")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # --- CHANGE: Indexing is now much simpler ---
    # We no longer need the multi_modal_llm or special prompts.
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )
    print(f"Index creation complete and stored in '{PERSIST_DIR}'.")
    return index

def query_existing_index(query_text):
    print(f"\nQuerying index with: '{query_text}'")
    db = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_collection = db.get_collection("thumbnail_styles_gemma_simple")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    query_engine = index.as_query_engine()
    response = query_engine.query(query_text)
    
    print("\n--- Raw Response ---")
    print(response)
    print("--------------------")
    
    print("\n--- Formatted Response ---")
    print(response.response)
    print("-------------------------")
    
    # Also print the source nodes for more context
    print("\n--- Source Nodes ---")
    for i, node in enumerate(response.source_nodes):
        print(f"Source Node {i+1}:")
        print(f"Content: {node.text[:200]}...")  # Print first 200 chars
        print(f"Score: {node.score}")
        print("-------------------")

if __name__ == "__main__":
    if not os.path.exists(PERSIST_DIR):
        create_and_store_index()
    else:
        print(f":Existing index found in '{PERSIST_DIR}'. Skipping creation.")

    test_query = "What is the most common color palette and mood found in these thumbnails?"
    query_existing_index(test_query)
