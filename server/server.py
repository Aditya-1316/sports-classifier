from flask import Flask, request, jsonify
import util
import os

app = Flask(__name__)


# FIX: Handle CORS preflight (OPTIONS) requests so browsers don't block cross-origin POSTs
@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
    return response


@app.route('/classify_image', methods=['GET', 'POST', 'OPTIONS'])
def classify_image():
    # Return early for preflight OPTIONS request
    if request.method == 'OPTIONS':
        return jsonify({}), 200

    image_data = request.form['image_data']
    response = jsonify(util.classify_image(image_data))
    return response


if __name__ == "__main__":
    print("Starting Python Flask Server For Sports Celebrity Image Classification")
    util.load_saved_artifacts()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)