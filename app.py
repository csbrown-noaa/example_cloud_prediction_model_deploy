from flask import Flask, request, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from app_utils.model_utils import process_yolo_results
from app_utils.gcs_utils import (
    download_uri_list_to_local,
    upload_files_from_disk_batch,
    download_gs_to_local,
)
import os
import tempfile
from waitress import serve

app = Flask(__name__)
CORS(app)


# Initialize model globally after app creation but before routes
def initialize_model():
    """Initialize YOLO model from GCS"""
    model_uri = os.getenv("AIP_MODEL_URI")
    if not model_uri:
        raise ValueError("AIP_MODEL_URI environment variable not set")

    local_model_name = model_uri.split("/")[-1]
    if not os.path.exists(local_model_name):
        print(f"Downloading model from {model_uri}")
        download_gs_to_local(model_uri, local_model_name)

    print(f"Loading model: {local_model_name}")
    return YOLO(local_model_name)


# Initialize model once
model = initialize_model()


@app.route("/isalive")
def is_alive():
    print("/isalive request")
    return Response(status=200)


@app.route("/predict", methods=["POST"])
def image_process_flow():
    try:
        # Validation
        if not request.json or "instances" not in request.json:
            return jsonify({"error": "Missing 'instances' in request body"}), 400

        # Constants
        CONF_THRESHOLD = 0.1
        VIDEO_EXTENSIONS = {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm",
            ".flv",
            ".wmv",
            ".m4v",
            ".3gp",
            ".ogv",
        }
        IMAGE_EXTENSIONS = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tiff",
            ".tif",
            ".webp",
            ".svg",
            ".gif",
        }

        uri_list = request.json["instances"]
        local_files = download_uri_list_to_local(
            uri_list, valid_file_types=[*VIDEO_EXTENSIONS, *IMAGE_EXTENSIONS]
        )

        if not local_files:
            return jsonify({"error": "No valid files found"}), 400

        # Stream YOLO results to minimize memory usage
        results_generator = model.predict(
            source=local_files,
            save=False,
            save_txt=False,
            save_frames=False,
            project="output",
            name="yolo_annotations",
            exist_ok=True,
            conf=CONF_THRESHOLD,
            stream=True,
        )

        # Use /tmp with tempfile - Vertex AI will clean up automatically
        # Automatically creates unique directory names (like /tmp/tmpXXXXXX/)
        temp_dir = tempfile.mkdtemp(prefix="yolo_results_")

        saved_files = []
        results_for_dataset = []

        for i, result in enumerate(results_generator):
            out_fname = os.path.join(temp_dir, f"out_{i}.png")
            result.save(out_fname)
            saved_files.append(out_fname)
            results_for_dataset.append(result)

        kwdataset = process_yolo_results(
            results_for_dataset, model.names, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS
        )

        output_bucket = os.getenv("AIP_OUTPUT_BUCKET")
        if not output_bucket:
            return jsonify({"error": "AIP_OUTPUT_BUCKET not configured"}), 500

        out_uris = upload_files_from_disk_batch(saved_files, output_bucket)
        # out_uris = write_images_to_storage(results, output_bucket)

        return jsonify(
            {
                "predictions": kwdataset.dataset,
                "images": dict(zip(uri_list, out_uris)),
            }
        )

    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    serve(app, host="0.0.0.0", port=8080)
