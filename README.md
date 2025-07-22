# Fish Segmentation Model

This repository contains a Dockerfile for building a container that hosts a fish segmentation model.

## Description

The fish segmentation model is designed to identify and segment fish in underwater images. It uses a pre-trained YOLOv11n-seg model, which is fine-tuned for fish detection.

## Build the Container

To build the container, navigate to the directory containing the Dockerfile and run the following command:

```bash
docker build -t optics-base-image .
```

## Run the Container

To run the container, use the following command:

```bash
docker run --name optics-base-image -e AIP_OUTPUT_BUCKET=ggn-nmfs-osi-dev-1-data -e AIP_MODEL_URI=gs://ggn-nmfs-osi-dev-1-data/fish-segmentation-model/yolo11n-seg-fish-trained.pt -p 8080:8080 -d optics-base-image
```

This command starts the container in detached mode, maps port 8080 of the host to port 8080 of the container, and sets the necessary environment variables for the model.

## Example Request

After running the container, you can send a prediction request using curl. Here's an example:

```bash
curl -H 'Content-Type: application/json' -d '{ "instances": ["gs://ggn-nmfs-osi-dev-1-data/test_greyscale_image_1.jpg", "gs://ggn-nmfs-osi-dev-1-data/test_greyscale_image_0.jpg"]}' -X POST http://localhost:8080/predict
```

This sends a request to the model with two image paths as instances. The model should return the segmentation results. The results will also be written to the output bucket.

## Run the container locally

```bash
gcloud auth application-default login
```

```bash
ls -la ~/.config/gcloud/application_default_credentials.json
```

Auythenticate with google cloud cli

```bash
docker build --platform linux/amd64 --no-cache -t optics-base-image .
```

```bash
docker run --name optics-base-image \
  -e AIP_OUTPUT_BUCKET=ggn-nmfs-osi-dev-1-data \
  -e AIP_MODEL_URI=gs://ggn-nmfs-osi-dev-1-data/fish-segmentation-model/yolo11n-seg-fish-trained.pt \
  -e GOOGLE_CLOUD_PROJECT=ggn-nmfs-osi-dev-1 \
  -e USE_NNPACK=0 \
  -e NNPACK_DISABLE=1 \
  -v ~/.config/gcloud:/root/.config/gcloud:ro \
  -e GOOGLE_APPLICATION_CREDENTIALS=/root/.config/gcloud/application_default_credentials.json \
  --user root \
  -p 8080:8080 \
  -d optics-base-image
```

Pass the google credentials location to the container

```bash
curl -H 'Content-Type: application/json' -d '{ "instances": ["gs://ggn-nmfs-osi-dev-1-data/sora-fishes.mp4"]}' -X POST http://localhost:8080/predict > predictions.json
```

Pipe response to a local file for inspection.
