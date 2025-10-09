import os
import random
import io
from PIL import Image as PIL_Image

from google import genai
from google.genai import types

# Initialize Gemini Client for generative tasks
gemini_client = genai.Client(vertexai=True, project=os.getenv("GOOGLE_CLOUD_PROJECT"), location=os.getenv("LOCATION"))

def get_reference_thumbnail():
    """Selects a random thumbnail from the local dataset to use as a style reference."""
    thumbnails_dir = "thumbnails"
    if os.path.exists(thumbnails_dir):
        thumbnail_files = [f for f in os.listdir(thumbnails_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        if thumbnail_files:
            return os.path.join(thumbnails_dir, random.choice(thumbnail_files))
    return None

def get_creative_direction(user_prompt: str, style_guidance: str) -> str:
    """Uses Gemini to brainstorm a creative direction for the thumbnail."""
    print("Brainstorming creative direction...")
    prompt = f"""
    You are a world-class YouTube Creative Director.
    Video Topic: "{user_prompt}"
    Channel Style Guide: "{style_guidance}"
    Based on the topic and style, brainstorm a specific, exciting scene for the thumbnail. Describe it in a single, detailed paragraph.
    """
    response = gemini_client.models.generate_content(model='gemini-2.5-pro', contents=prompt)
    return response.text.strip()

def generate_thumbnail_image(prompt: str, style: str, creative_direction: str, reference_image_path: str = None) -> PIL_Image.Image | None:
    """Generates the final thumbnail image using Gemini."""
    print("Generating final thumbnail image...")
    final_prompt = f"Generate a YouTube thumbnail about: '{prompt}'. Style guidance: \"{style}\". Creative Direction: \"{creative_direction}\". Use the reference image for style, but create new content."
    
    parts = [types.Part.from_text(text=final_prompt)]
    if reference_image_path and os.path.exists(reference_image_path):
        with open(reference_image_path, "rb") as f:
            image_data = f.read()
        parts.insert(0, types.Part.from_bytes(data=image_data, mime_type="image/png"))
    
    contents = [types.Content(role="user", parts=parts)]
    
    config = types.GenerateContentConfig(
        temperature=1.0, top_p=0.95, response_modalities=["IMAGE"],
        safety_settings=[
            types.SafetySetting(category=c, threshold="BLOCK_NONE") for c in
            ["HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_DANGEROUS_CONTENT", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_HARASSMENT"]
        ]
    )

    try:
        response = gemini_client.models.generate_content(model="gemini-2.5-flash-image", contents=contents, config=config)
        image_bytes = response.candidates[0].content.parts[0].inline_data.data
        return PIL_Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        print(f"ERROR: Image generation failed: {e}")
        return None
