import os
import weaviate
from google import genai
import google.auth

# --- 1. INITIALIZE CLIENTS ---

# Initialize the genai Client for Vertex AI, consistent with other services
# This will handle authentication automatically via the service account in Docker
try:
    gemini_client = genai.Client(vertexai=True, project=os.getenv("GOOGLE_CLOUD_PROJECT"), location=os.getenv("LOCATION"))
    print("✅ GenAI client for embeddings initialized.")
except Exception as e:
    print(f"❌ Failed to initialize GenAI client: {e}")
    gemini_client = None

# Initialize Weaviate Client
try:
    weaviate_client = weaviate.connect_to_custom(
        http_host="weaviate",
        http_port=8080,
        http_secure=False,
        grpc_host="weaviate",
        grpc_port=50051,
        grpc_secure=False
    )
    print("✅ Weaviate client initialized and connected.")
except Exception as e:
    print(f"❌ Failed to connect to Weaviate: {e}")
    weaviate_client = None

# --- 2. HELPER TO GET EMBEDDINGS (NOW USING GEMMA) ---
def get_embedding(text: str) -> list[float]:
    """Generates an embedding for a given text using the Gemma-based model."""
    if not gemini_client:
        raise Exception("GenAI client not initialized.")
        
    # The correct API model name for the Gemma-based text embedding model
    model_name = "text-embedding-004"
    
    # Use the simple embed_content function from the unified library
    response = gemini_client.models.embed_content(
        model=model_name,
        contents=text,
    )
    
    return response.embeddings[0].values

# --- 3. THE RAG QUERY FUNCTION ---
def query_weaviate_for_style(query_text: str, class_name="Thumbnail"):
    """
    Performs a vector search in Weaviate to find the most similar thumbnail styles.
    """
    if not weaviate_client or not weaviate_client.is_ready():
        print("❌ Weaviate client not ready. Returning default style.")
        return "vibrant and colorful, high contrast, bold text"
        
    print(f"Querying Weaviate with: '{query_text}'")

    try:
        thumbnails = weaviate_client.collections.get(class_name)
        
        # We specify "RETRIEVAL_QUERY" because we're using this vector to find documents
        query_vector = get_embedding(query_text)

        result = thumbnails.query.near_vector(
            near_vector=query_vector,
            limit=1,
            return_properties=["video_title", "style_summary"]
        )

        if not result.objects:
            return "vibrant and colorful, high contrast, bold text"

        style_summary = result.objects[0].properties["style_summary"]
        print(f"Weaviate retrieved style: {style_summary}")
        return style_summary

    except Exception as e:
        print(f"Error querying Weaviate: {e}")
        return "vibrant and colorful, high contrast, bold text"
