import os
import json
from PIL import Image
from dotenv import load_dotenv
from tqdm import tqdm
# Import the genai library as per the documentation
from google import genai
from google.genai import types

load_dotenv()
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv("LOCATION")
if not PROJECT_ID or not LOCATION:
    raise ValueError("PROJECT_ID and LOCATION must be set in your .env file")
# --- 1. CONFIGURE YOUR PROJECT ---
google_api_key = os.getenv("GOOGLE_CLOUD_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_CLOUD_API_KEY not found in environment variables")

# CORRECT SYNTAX: Create a client instance as shown in the README.md
# This client will be used to make API calls.
client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

print("✅ Setup complete! Using genai.Client for thumbnail analysis.")

# --- 2. DEFINE THE NEW, DETAILED JSON SCHEMA ---
STRUCTURED_PROMPT_TEMPLATE = """
You are an expert YouTube thumbnail analyst. Your task is to analyze the given thumbnail image and return a structured JSON object based on the provided schema. Be detailed, objective, and focus on elements that contribute to the thumbnail's effectiveness.

Do not include any text outside of the JSON object. Do not use markdown.

Video Title: "{video_title}"

JSON Schema to populate:
{{
  "thumbnail_url": "N/A",
  "video_title": "{video_title}",
  "visual_analysis": {{
    "primary_subject": "Describe the main subject, their action, and expression. e.g., 'MrBeast smiling and pointing towards a map of Africa.'",
    "secondary_subjects": "List other key people or objects as an array of strings.",
    "composition": "Describe the layout. e.g., 'Rule of thirds, with the main subject on the left, looking right.'",
    "emotional_valence": "List the key emotions conveyed as an array of strings. e.g., [\"Joyful\", \"Hopeful\", \"Impactful\"]",
    "color_palette": {{
      "dominant_colors": "List the 3-5 most dominant hex colors as an array of strings.",
      "description": "Describe the overall color scheme. e.g., 'Vibrant and high-contrast with bright blues and earthy oranges.'"
    }},
    "typography": {{
      "style": "Describe the font style. e.g., 'Bold, sans-serif, heavy drop shadow.'",
      "text_on_image": "The exact text visible on the thumbnail, if any.",
      "color": "Describe the text color scheme."
    }},
    "branding_elements": "List any recurring branding elements as an array of strings. e.g., [\"MrBeast logo\", \"Surprised face pose\"]",
    "key_objects_and_iconography": "List key objects or symbols. e.g., [\"Cash stacks\", \"Explosions\", \"Arrows and circles\"]",
    "overall_style_tags": "List descriptive tags for the overall style as an array of strings. e.g., [\"High-energy\", \"Clickbait-optimized\", \"Human-centric\"]"
  }},
  "contextual_analysis": {{
    "video_summary": "A brief, generated summary of what the video is likely about based on the title and thumbnail.",
    "content_category": "Categorize the content. e.g., [\"Philanthropy\", \"Challenge\", \"Travel\"]",
    "target_audience": "Describe the likely target audience."
  }}
}}
"""

def generate_description(image_path: str) -> dict:
    """Generates a structured JSON description for a single image using the client."""
    img = Image.open(image_path).convert("RGB")
    
    filename = os.path.basename(image_path)
    video_title = os.path.splitext(filename)[0].replace('-', ' ').replace('_', ' ').title()
    
    prompt = STRUCTURED_PROMPT_TEMPLATE.format(video_title=video_title)
    
    # CORRECT SYNTAX: Call the generate_content method on the client's model service
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt, img],
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"An error occurred for {filename}: {e}")
        return None

# --- 3. MAIN EXECUTION ---
if __name__ == "__main__":
    thumbnail_dir = "thumbnails"
    metadata_dir = "metadata"
    os.makedirs(metadata_dir, exist_ok=True)

    image_files = [f for f in os.listdir(thumbnail_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

    print(f"Starting pre-processing for {len(image_files)} thumbnails...")
    for filename in tqdm(image_files, desc="Processing Thumbnails"):
        image_path = os.path.join(thumbnail_dir, filename)
        json_filename = os.path.splitext(filename)[0] + ".json"
        json_path = os.path.join(metadata_dir, json_filename)
        
        description_json = generate_description(image_path)
        
        if description_json:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(description_json, f, indent=2)
        else:
            print(f"Skipping {filename} due to an issue generating the description.")

    print(f"✅ Pre-processing complete. All descriptions saved to the '{metadata_dir}' folder.")
    # It's good practice to close the client when done in a script.
    client.close()
