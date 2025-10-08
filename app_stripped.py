import vertexai
from vertexai.generative_models import GenerativeModel, Part, Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image as PIL_Image
import io
import re
import os
import sys
import random
from dotenv import load_dotenv
import base64
from google import genai
from google.genai import types

load_dotenv()
# --- 1. CONFIGURE YOUR PROJECT ---
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = "us-central1"
vertexai.init(project=PROJECT_ID, location=LOCATION)
print("✅ Setup complete!")

# Load environment variables for API key
google_api_key = os.getenv("GOOGLE_CLOUD_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

# --- 2. IMPORT RAG MODULE ---
# Add the directory containing rag.py to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import rag
    print("✅ RAG module imported successfully")
except ImportError as e:
    print(f"❌ Failed to import RAG module: {e}")
    rag = None

# --- 3. PIPELINE FUNCTIONS (API-only) ---
def get_reference_thumbnail():
    """Select a random thumbnail from the dataset to use as reference"""
    thumbnails_dir = "thumbnails"
    if os.path.exists(thumbnails_dir):
        thumbnail_files = [f for f in os.listdir(thumbnails_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        if thumbnail_files:
            reference_file = random.choice(thumbnail_files)
            reference_path = os.path.join(thumbnails_dir, reference_file)
            print(f"Using '{reference_file}' as reference thumbnail")
            return reference_path
    print("No thumbnails found for reference. Proceeding without visual reference.")
    return None

def query_rag_for_style(user_prompt):
    print("Querying RAG for stylistic context...")
    
    if not rag:
        print("RAG module not available. Using default style.")
        return "vibrant and colorful, high contrast, bold text, dramatic lighting, 8k"
    
    try:
        # Query the RAG system for style guidance
        style_query = "Based on the thumbnail analysis, what are the key stylistic elements that define this channel's thumbnails? Focus on color palette, mood, text style, and overall composition. Provide a concise summary."
        
        # We'll use a modified version of the query function from rag.py
        # Create a custom query function that returns just the response text
        PERSIST_DIR = "./chroma_db_gemma_simple"
        db = rag.chromadb.PersistentClient(path=PERSIST_DIR)
        chroma_collection = db.get_collection("thumbnail_styles_gemma_simple")
        vector_store = rag.ChromaVectorStore(chroma_collection=chroma_collection)
        index = rag.VectorStoreIndex.from_vector_store(vector_store=vector_store)
        query_engine = index.as_query_engine()
        response = query_engine.query(style_query)
        
        # Extract the style guidance from the response
        style_guidance = response.response
        print(f"RAG extracted style guidance: {style_guidance}")
        
        return style_guidance
    except Exception as e:
        print(f"Error querying RAG: {e}")
        return "vibrant and colorful, high contrast, bold text, dramatic lighting, 8k"

def generate_thumbnail(prompt, style, reference_image_path=None):
    print("Step 1: Generating initial thumbnail with Gemini...")
    
    # Create a client with API key
    client = genai.Client(
        vertexai=True,
        api_key=google_api_key,
    )
    
    # Prepare the parts for the prompt
    parts = []
    
    # Add reference image if provided
    if reference_image_path and os.path.exists(reference_image_path):
        with open(reference_image_path, "rb") as f:
            image_data = f.read()
        reference_image = types.Part.from_bytes(
            data=image_data,
            mime_type="image/webp",  # Using webp as in the reference code
        )
        parts.append(reference_image)
        print(f"Added reference image: {reference_image_path}")
    
    # Create the text prompt
    if reference_image_path:
        text_prompt = f"Generate an image for a YouTube thumbnail about: '{prompt}'. Style guidance: {style}. Use the reference image as a visual guide for the style, composition, and overall aesthetic. Match the visual style but create entirely new content based on the prompt."
    else:
        text_prompt = f"Generate an image for a YouTube thumbnail about: '{prompt}'. Style guidance: {style}"
    
    parts.append(types.Part.from_text(text=text_prompt))
    
    # Create content with the parts
    contents = [
        types.Content(
            role="user",
            parts=parts
        ),
    ]
    
    # Set up the generation config with the same parameters as the playground
    generate_content_config = types.GenerateContentConfig(
        temperature=1,
        top_p=0.95,
        max_output_tokens=32768,
        response_modalities=["TEXT", "IMAGE"],
        safety_settings=[
            types.SafetySetting(
                category="HARM_CATEGORY_HATE_SPEECH",
                threshold="OFF"
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_DANGEROUS_CONTENT",
                threshold="OFF"
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                threshold="OFF"
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_HARASSMENT",
                threshold="OFF"
            ),
        ],
    )
    
    # Use the correct model name
    model = "gemini-2.5-flash-image"
    
    # Generate the content
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=generate_content_config,
    )
    
    # --- FIX: Handle the response structure correctly ---
    # The response contains candidates, each with content parts
    for candidate in response.candidates:
        for part in candidate.content.parts:
            # Check if this part has inline_data (which contains the image)
            if hasattr(part, 'inline_data') and part.inline_data is not None:
                # Extract the image data from inline_data
                image_bytes = part.inline_data.data
                image = PIL_Image.open(io.BytesIO(image_bytes))
                return image
            
    # If the loop finishes and no image was found
    print("ERROR: Gemini did not return an image.")
    return None

def extract_assets(original_thumbnail: PIL_Image.Image):
    print("Step 2: Extracting assets using Gemini...")
    
    # Create a client with API key
    client = genai.Client(
        vertexai=True,
        api_key=google_api_key,
    )
    
    extracted_assets = []

    img_byte_arr = io.BytesIO()
    original_thumbnail.save(img_byte_arr, format='PNG')
    image_part = types.Part.from_bytes(
        data=img_byte_arr.getvalue(), 
        mime_type="image/png"
    )

    print(" - Identifying distinct assets in the image...")
    identification_prompt = "Analyze the provided image and list the main, distinct visual assets as a simple, numbered list. For example: '1. A man with a headset. 2. A glowing neural network.'"
    
    # Use the correct model name
    model = "gemini-2.5-flash-image"
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Content(
                role="user",
                parts=[
                    image_part,
                    types.Part.from_text(text=identification_prompt)
                ]
            )
        ]
    )
    asset_list_text = response.text
    print(f" - Gemini identified the following assets:\n{asset_list_text}")

    asset_descriptions = re.findall(r'\d+\.\s*(.*)', asset_list_text)

    for desc in asset_descriptions:
        print(f" - Extracting '{desc}'...")
        extraction_prompt = f"From the provided original image, perfectly isolate only the '{desc}'. Place it on a pitch-black background."
        
        extraction_response = client.models.generate_content(
            model=model, # Use the same correct model
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        image_part,
                        types.Part.from_text(text=extraction_prompt)
                    ]
                )
            ]
        )
        
        # --- FIX: Handle the response structure correctly for asset extraction ---
        image_found = False
        for candidate in extraction_response.candidates:
            for part in candidate.content.parts:
                # Check if this part has inline_data (which contains the image)
                if hasattr(part, 'inline_data') and part.inline_data is not None:
                    # Extract the image data from inline_data
                    asset_bytes = part.inline_data.data
                    asset_image = PIL_Image.open(io.BytesIO(asset_bytes))
                    extracted_assets.append(asset_image)
                    image_found = True
                    break # Stop after finding the first image
            if image_found:
                break
        
        if not image_found:
             print(f"   - WARNING: Could not extract '{desc}'. Model did not return an image.")
            
    return extracted_assets


# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    user_prompt = "A man is mind-blown after an AI uncovers a secret, with a glowing neural network in the background"
    style_context = query_rag_for_style(user_prompt)
    
    # Get a reference thumbnail from the dataset
    reference_thumbnail_path = get_reference_thumbnail()
    
    thumbnail = generate_thumbnail(user_prompt, style_context, reference_thumbnail_path)
    
    if thumbnail:
        thumbnail.save("1_generated_thumbnail.png")
        
        assets = extract_assets(thumbnail)
        
        print("\nPipeline complete! Saving outputs...")
        for i, asset in enumerate(assets):
            asset.save(f"2_asset_{i+1}.png")

        print("Displaying results...")
        num_images = len(assets) + 2  # +2 to include reference thumbnail
        fig, axs = plt.subplots(1, num_images, figsize=(5 * num_images, 5))
        
        if num_images == 1:
            axs = [axs]

        # Display reference thumbnail if available
        if reference_thumbnail_path:
            ref_img = PIL_Image.open(reference_thumbnail_path)
            axs[0].imshow(ref_img)
            axs[0].set_title("Reference Thumbnail")
            axs[0].axis('off')
            start_idx = 1
        else:
            start_idx = 0

        # Display generated thumbnail
        axs[start_idx].imshow(thumbnail)
        axs[start_idx].set_title("Generated Thumbnail")
        axs[start_idx].axis('off')
        
        # Display extracted assets
        if assets:
            for i, asset in enumerate(assets):
                axs[start_idx + 1 + i].imshow(asset)
                axs[start_idx + 1 + i].set_title(f"Asset {i+1}")
                axs[start_idx + 1 + i].axis('off')
            
        plt.tight_layout()
        plt.show()
    else:
        print("Failed to generate thumbnail.")
