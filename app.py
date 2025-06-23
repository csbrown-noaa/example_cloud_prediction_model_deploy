import torch
from flask import Flask, request, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from app_utils.model_utils import extract_bounding_boxes
from app_utils.gcs_utils import download_uri_list_to_local, write_images_to_storage, download_gs_to_local
import os
from waitress import serve


app = Flask(__name__)
CORS(app)

# TODO: 
# Is it possible to mount the storage bucket as a volume within VertexAI so we dont have to copy the files?
# Create a function that takes videos and converts them into a list of images
# Keep the filename for the outputs?
# Create more abstract framework that supports other model types
# Create pubsub to automatically send request when a file is uploaded
#

# Health check route
@app.route("/isalive")
def is_alive():
    print("/isalive request")
    status_code = Response(status=200)
    return status_code

# image detection route
@app.route('/predict', methods=['POST'])
def image_process_flow():
    
    uri_list = request.json['instances']

    local_files = download_uri_list_to_local(uri_list, valid_file_types = ['jpg', 'jpeg', 'png'])

    results = model(local_files)  # List of Results objects

    out_uris = write_images_to_storage(results,  os.getenv('AIP_OUTPUT_BUCKET'))

    labels, coordinates, confidence = extract_bounding_boxes(results)
## output format is important to succefully deploy it on gcp vertex ai endpoint
    return jsonify({
        "predictions": [{'coordinates':coordinates,'label':labels,'confidence':confidence}],
        "images": dict(zip(uri_list, out_uris))
    })

local_model_name = os.getenv('AIP_MODEL_URI').split('/')[-1]
if not os.path.exists(local_model_name):
    download_gs_to_local(os.getenv('AIP_MODEL_URI'), local_model_name)
model = YOLO(local_model_name)

if __name__ == '__main__':
    serve(app, host='0.0.0.0', port=8080)
