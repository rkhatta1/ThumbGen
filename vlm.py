import os
import torch
import json
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm # For the progress bar

# --- 1. SETUP MODELS AND PROMPT ---
print("Loading local VLM: apple/FastVLM-0.5B...")
MODEL_ID = "apple/FastVLM-0.5B"
IMAGE_TOKEN_INDEX = -200

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="cuda",
    trust_remote_code=True,
)
print("Local VLM loaded successfully!")

STRUCTURED_PROMPT = """
Analyze this YouTube thumbnail and provide a detailed breakdown in the following JSON format.
Do not include any text outside of the JSON object.

{
  "mood": "Describe the overall mood (e.g., exciting, mysterious, funny, dramatic).",
  "color_palette": "List the 3-5 most dominant colors, comma-separated (e.g., yellow, blue, black, white).",
  "sentiment": "Describe the sentiment conveyed by the people or subjects (e.g., shock, happiness, curiosity).",
  "subject_description": "Describe the main subject(s) in detail, including their actions and expressions.",
  "background_description": "Describe the background scene or elements.",
  "typography_style": "Describe the style of any text (e.g., bold, sans-serif, colorful, outlined)."
}
"""

def generate_description(image_path: str) -> str:
    """Generates a structured JSON description for a single image."""
    image = Image.open(image_path).convert("RGB")
    
    messages = [{"role": "user", "content": f"<image>\n{STRUCTURED_PROMPT}"}]
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    pre, post = rendered.split("<image>", 1)

    pre_ids = tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
    attention_mask = torch.ones_like(input_ids, device=model.device)

    px = model.get_vision_tower().image_processor(images=image, return_tensors="pt")["pixel_values"]
    px = px.to(model.device, dtype=model.dtype)

    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=px,
            max_new_tokens=256,
        )
    
    decoded_text = tokenizer.decode(out[0], skip_special_tokens=True)
    response_text = decoded_text.split("assistant")[-1].strip()
    return response_text

# --- 2. MAIN EXECUTION ---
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
        
        # Generate the description
        description_json_str = generate_description(image_path)
        
        # Save the structured JSON description to a file
        with open(json_path, 'w', encoding='utf-8') as f:
            f.write(description_json_str)

    print(f"✅ Pre-processing complete. All descriptions saved to the '{metadata_dir}' folder.")
