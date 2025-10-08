import os
import sys
import random
import io
from dotenv import load_dotenv
from PIL import Image as PIL_Image
import matplotlib.pyplot as plt

# Import both Google AI and Vertex AI SDKs
import vertexai
from vertexai.generative_models import GenerativeModel as VertexGenerativeModel, Part
from google import genai
from google.genai import types

load_dotenv()

# --- 1. CONFIGURE YOUR PROJECT ---
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = "us-central1"
if not PROJECT_ID or not LOCATION:
    raise ValueError("PROJECT_ID and LOCATION must be set in your .env file")

# Configure the Vertex AI SDK - this is good practice
vertexai.init(project=PROJECT_ID, location=LOCATION)

# CORRECT SYNTAX FOR VERTEX AI: Create a client that uses your gcloud login
gemini_client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

print("✅ Setup complete! Using genai.Client and vertexai SDKs with OAuth.")

# --- 2. IMPORT RAG MODULE ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import rag
    print("✅ RAG module imported successfully")
except ImportError as e:
    print(f"❌ Failed to import RAG module: {e}")
    rag = None

# --- 3. PIPELINE FUNCTIONS --- (No changes needed in the functions themselves)
def get_reference_thumbnail():
    # ... (this function remains unchanged)
    thumbnails_dir = "thumbnails"
    if os.path.exists(thumbnails_dir):
        thumbnail_files = [f for f in os.listdir(thumbnails_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        if thumbnail_files:
            reference_file = random.choice(thumbnail_files)
            reference_path = os.path.join(thumbnails_dir, reference_file)
            print(f"Using '{reference_file}' as reference thumbnail")
            return reference_path
    print("No thumbnails found for reference.")
    return None

def query_rag_for_style(user_prompt):
    # ... (this function remains unchanged)
    print("Querying RAG for stylistic context...")
    if not rag:
        return "vibrant, high-contrast, bold text, dramatic lighting"
    try:
        style_query = f"Analyze the channel's style for a video about '{user_prompt}'. Synthesize the common emotional_valence, color_palette, typography_style, and overall_style_tags into a concise, descriptive paragraph for an AI image generator."
        PERSIST_DIR = "./chroma_db_gemma_simple"
        db = rag.chromadb.PersistentClient(path=PERSIST_DIR)
        chroma_collection = db.get_collection("thumbnail_styles_gemma_simple")
        vector_store = rag.ChromaVectorStore(chroma_collection=chroma_collection)
        index = rag.VectorStoreIndex.from_vector_store(vector_store=vector_store)
        query_engine = index.as_query_engine()
        response = query_engine.query(style_query)
        style_guidance = response.response
        print(f"RAG extracted style guidance: {style_guidance}")
        return style_guidance
    except Exception as e:
        print(f"Error querying RAG: {e}")
        return "vibrant, high-contrast, bold text, dramatic lighting"

def get_creative_direction(user_prompt, style_guidance):
    """Uses the genai.Client to brainstorm a creative direction."""
    print("Brainstorming creative direction with Gemini...")
    
    prompt = f"""
    You are a world-class YouTube Creative Director. Your job is to design a compelling, high-CTR thumbnail concept.
    Video Topic: "{user_prompt}"
    Channel Style Guide: "{style_guidance}"
    Based on the topic and style, brainstorm a specific, exciting scene for the thumbnail. Describe the scene in a single, detailed paragraph. Be specific about subjects, actions, and expressions.
    """
    
    response = gemini_client.models.generate_content(
        model='gemini-2.5-pro',
        contents=prompt
    )
    creative_direction = response.text.strip()
    print(f"Generated Creative Direction: {creative_direction}")
    return creative_direction

def generate_thumbnail(prompt, style, creative_direction, reference_image_path=None):
    """Generates the final thumbnail using your preferred high-performance settings."""
    print("Generating final thumbnail with preferred settings...")

    # Combine all text into the final prompt
    final_prompt = f"""
    Generate an image for a YouTube thumbnail about: '{prompt}'.
    
    Style guidance: "{style}"
    
    Creative Direction: "{creative_direction}"
    
    Use the reference image ONLY as a visual guide for the style, composition, and overall aesthetic. Match the visual style but create entirely new content based on the prompt.
    """
    
    # Prepare the parts for the prompt
    parts = [types.Part.from_text(text=final_prompt)]
    if reference_image_path and os.path.exists(reference_image_path):
        with open(reference_image_path, "rb") as f:
            image_data = f.read()
        reference_image_part = types.Part.from_bytes(
            data=image_data, mime_type="image/png"  # More robust than hardcoding webp
        )
        parts.insert(0, reference_image_part)
        print(f"Added reference image: {reference_image_path}")
    
    contents = [types.Content(role="user", parts=parts)]

    # --- YOUR CUSTOM SETTINGS ARE APPLIED HERE ---
    generation_config = types.GenerateContentConfig(
        temperature=1.0,
        top_p=0.95,
        max_output_tokens=8192, # Using a more standard value
        response_modalities=["IMAGE"], # We only want an image back
        safety_settings=[
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
        ],
    )

    # A powerful model known for high-quality image generation
    model_name = "gemini-2.5-flash-image"
    
    try:
        # Use a non-streaming call for simplicity when getting one image
        response = gemini_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=generation_config,
        )
        
        # Extract the image data directly from the response part
        image_bytes = response.candidates[0].content.parts[0].inline_data.data
        return PIL_Image.open(io.BytesIO(image_bytes))

    except Exception as e:
        print(f"ERROR: Image generation failed: {e}")
        return None

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    user_prompt = "F1 driver VS Nascar driver"
    
    style_context = query_rag_for_style(user_prompt)
    creative_direction = get_creative_direction(user_prompt, style_context)
    reference_thumbnail_path = get_reference_thumbnail()
    thumbnail = generate_thumbnail(user_prompt, style_context, creative_direction, reference_thumbnail_path)
    
    if thumbnail:
        print("\nPipeline complete! Saving and displaying output...")
        thumbnail.save("generated_thumbnail_creative.png")

        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        
        if reference_thumbnail_path:
            ref_img = PIL_Image.open(reference_thumbnail_path)
            axs[0].imshow(ref_img)
            axs[0].set_title("Reference Thumbnail")
            axs[0].axis('off')
        
        axs[1].imshow(thumbnail)
        axs[1].set_title("Generated Thumbnail")
        axs[1].axis('off')
        
        plt.tight_layout()
        plt.show()
    else:
        print("Failed to generate thumbnail.")
    
    gemini_client.close()
