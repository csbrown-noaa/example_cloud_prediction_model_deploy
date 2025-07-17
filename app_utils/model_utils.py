from pathlib import Path
import kwcoco


def process_yolo_results(results, model_names, video_extensions, image_extensions):
    """Process YOLO results and return a new kwcoco dataset."""
    # Initialize new kwcoco dataset
    kwdataset = kwcoco.CocoDataset()

    # Add categories from YOLO model
    for class_id, class_name in model_names.items():
        kwdataset.add_category(name=class_name, id=class_id)

    frame_counter = {}

    for result in results:
        source_path = Path(result.path).resolve()
        height, width = result.orig_img.shape[:2]
        file_extension = source_path.suffix.lower()

        if file_extension in video_extensions:
            video_name = source_path.stem
            if video_name not in frame_counter:
                frame_counter[video_name] = 0
            else:
                frame_counter[video_name] += 1
            frame_filename = f"{video_name}_{frame_counter[video_name]}.jpg"
            relative_path = frame_filename
        elif file_extension in image_extensions:
            # Use just the filename instead of relative path
            relative_path = source_path.name
        else:
            print(f"Skipping unsupported file type: {source_path}")
            continue

        img_id = kwdataset.add_image(
            file_name=relative_path,
            height=height,
            width=width,
        )

        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                # Get bounding box in COCO format (x, y, width, height)
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                class_id = int(boxes.cls[i])
                confidence = float(boxes.conf[i])

                segmentation = None
                if result.masks is not None and i < len(result.masks.xy):
                    # convert mask polygon to COCO format
                    polygon = result.masks.xy[i]
                    if len(polygon) > 0:
                        segmentation = [polygon.flatten().tolist()]

                kwdataset.add_annotation(
                    image_id=img_id,
                    category_id=class_id,
                    bbox=bbox,
                    segmentation=segmentation,
                    score=confidence,
                )

    return kwdataset


def extract_bounding_boxes(results):
    cords = []
    confs = []
    labels = []
    for result in results:

        boxes = result.boxes  # Boxes object for bbox outputs
        class_map = result.names
        for b in boxes:
            ## single object info below
            conf = float(b.conf[0])
            class_raw = float(b.cls[0])
            class_mapped = class_map[class_raw]
            xyxy = b.xyxy.tolist()[0]
            xywh = b.xywh.tolist()[0]
            confs.append(conf)
            cords.append(xyxy)
            labels.append(class_mapped)
    return [labels, cords, confs]
