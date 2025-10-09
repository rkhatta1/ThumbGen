import io
from flask import Blueprint, request, jsonify, send_file
from services import get_creative_direction, generate_thumbnail_image, get_reference_thumbnail
from rag import query_weaviate_for_style

main_routes = Blueprint('main_routes', __name__)

@main_routes.route('/generate', methods=['POST'])
def handle_generate():
    data = request.get_json()
    if not data or 'prompt' not in data:
        return jsonify({"error": "Missing 'prompt' in request body"}), 400

    user_prompt = data['prompt']
    
    # 1. Query Weaviate for style guidance
    style_context = query_weaviate_for_style(user_prompt)

    # 2. Get creative direction from Gemini
    creative_direction = get_creative_direction(user_prompt, style_context)

    # 3. Get a random reference image (can be improved later)
    reference_path = get_reference_thumbnail()
    
    # 4. Generate the final image
    thumbnail_image = generate_thumbnail_image(
        user_prompt,
        style_context,
        creative_direction,
        reference_path
    )

    if thumbnail_image:
        img_io = io.BytesIO()
        thumbnail_image.save(img_io, 'PNG')
        img_io.seek(0)
        return send_file(img_io, mimetype='image/png')
    else:
        return jsonify({"error": "Failed to generate thumbnail"}), 500
