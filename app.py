from flask import Flask
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Import and register the routes
from routes import main_routes

app = Flask(__name__)
app.register_blueprint(main_routes)

if __name__ == '__main__':
    # This is for local development. Gunicorn will run this in production.
    app.run(host='0.0.0.0', port=5000, debug=True)
