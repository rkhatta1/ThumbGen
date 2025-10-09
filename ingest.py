import os
import json
from tqdm import tqdm
from weaviate.classes.config import Configure, Property, DataType
from rag import weaviate_client, get_embedding
from vlm import generate_description

def ingest_data():
    """
    Processes thumbnails, generates metadata and embeddings, and batch-imports them into Weaviate.
    """
    if not weaviate_client or not weaviate_client.is_ready():
        print("❌ Weaviate client not ready. Ingestion aborted.")
        return

    collection_name = "Thumbnail"

    # 1. Create the 'Thumbnail' collection if it doesn't exist
    if not weaviate_client.collections.exists(collection_name):
        print(f"Creating '{collection_name}' collection in Weaviate...")
        weaviate_client.collections.create(
            name=collection_name,
            properties=[
                Property(name="video_title", data_type=DataType.TEXT),
                Property(name="style_summary", data_type=DataType.TEXT),
                # CORRECTED: Store the full JSON analysis as plain text (DataType.TEXT).
                Property(name="full_analysis", data_type=DataType.TEXT),
            ],
            # CORRECTED: Use the new `vector_config` argument instead of `vectorizer_config`.
            vector_config=Configure.Vectors.self_provided()
        )
        print(f"✅ '{collection_name}' collection created.")
    else:
        print(f"ℹ️ '{collection_name}' collection already exists. Continuing...")

    # Get the collection object
    thumbnails = weaviate_client.collections.get(collection_name)
    
    thumbnail_dir = "thumbnails"
    image_files = [f for f in os.listdir(thumbnail_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

    print(f"Starting data ingestion for {len(image_files)} thumbnails...")
    with thumbnails.batch.dynamic() as batch:
        for filename in tqdm(image_files, desc="Ingesting Thumbnails"):
            image_path = os.path.join(thumbnail_dir, filename)
            
            description_json = generate_description(image_path)
            if not description_json:
                print(f"Skipping {filename}, failed to generate description.")
                continue

            visuals = description_json.get('visual_analysis', {})
            style_summary = (
                f"A thumbnail with a '{visuals.get('emotional_valence', ['neutral'])[0]}' mood. "
                f"Colors: {visuals.get('color_palette', {}).get('description', 'varied')}. "
                f"Typography: {visuals.get('typography', {}).get('style', 'standard')}."
            )

            vector = get_embedding(style_summary)

            properties = {
                "video_title": description_json.get("video_title", "Untitled"),
                "style_summary": style_summary,
                "full_analysis": json.dumps(description_json),
            }

            batch.add_object(
                properties=properties,
                vector=vector
            )
            
    print("✅ Data ingestion complete!")

if __name__ == "__main__":
    ingest_data()
    weaviate_client.close()
