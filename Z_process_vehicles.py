import os
import torch
from torchvision import models, transforms
from PIL import Image

# Vehicle classes for counting
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

# Load the Faster R-CNN model
model = models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

# Define image preprocessing transforms
transform = transforms.Compose([
    transforms.Resize((1280, 1280)),  # Resize image to 1280x1280
    transforms.ToTensor()            # Convert PIL image to PyTorch tensor
])

# Set thresholds
CONFIDENCE_THRESHOLD = 0.10  # Confidence threshold for detections
IOU_THRESHOLD = 0.5          # IoU threshold for filtering boxes


def extract_vehicle_counts(frcnn_predictions):
    """
    Extracts vehicle counts from Faster R-CNN predictions.
    Args:
        frcnn_predictions (list): Predictions from Faster R-CNN.
    Returns:
        dict: Vehicle counts {class: count}.
    """
    # Mapping COCO label indices to VEHICLE_CLASSES
    coco_to_vehicle_classes = {
        3: "car",         # COCO label 3 → "car"
        4: "motorcycle",  # COCO label 4 → "motorcycle"
        6: "bus",         # COCO label 6 → "bus"
        8: "truck"        # COCO label 8 → "truck"
    }

    # Initialize vehicle counts
    vehicle_counts = {cls: 0 for cls in VEHICLE_CLASSES}

    for prediction in frcnn_predictions:
        boxes = prediction['boxes']
        labels = prediction['labels']
        scores = prediction['scores']

        for box, label, score in zip(boxes, labels, scores):
            if score >= CONFIDENCE_THRESHOLD and label.item() in coco_to_vehicle_classes:
                class_name = coco_to_vehicle_classes[label.item()]
                vehicle_counts[class_name] += 1

    return vehicle_counts


def filter_boxes_by_iou(boxes, scores, iou_threshold):
    """
    Filters bounding boxes based on IoU threshold.
    Args:
        boxes (Tensor): Bounding boxes predicted by Faster R-CNN.
        scores (Tensor): Confidence scores for each box.
        iou_threshold (float): IoU threshold for filtering.
    Returns:
        Tensor, Tensor: Filtered boxes and scores.
    """
    keep = torch.ops.torchvision.nms(boxes, scores, iou_threshold)  # Non-Maximum Suppression
    return boxes[keep], scores[keep]


def detect_objects_for_all_remaining_roads(roads, scan_index):
    """
    Detect objects for all remaining roads using Faster R-CNN.
    Args:
        roads (list): List of road identifiers (e.g., ["road_1", "road_2"]).
        scan_index (int): Index of the image file to process (e.g., 1 for image1.jpg).
    Returns:
        dict: Detected vehicle counts for each road.
    """
    detected_counts = {}
    for road in roads:
        road_number = road.split("_")[1]  # Extract road number (e.g., "1" from "road_1")
        folder_path = f"data/{road_number}.1"  # Construct folder path
        image_file = os.path.join(folder_path, f"image{scan_index}.jpg")  # Construct file path

        if not os.path.exists(image_file):
            print(f"Warning: {image_file} does not exist. Skipping this road.")
            detected_counts[road] = {cls: 0 for cls in VEHICLE_CLASSES}
            continue

        print(f"Running object detection on file: {image_file}")
        image = Image.open(image_file).convert("RGB")  # Open the image
        input_tensor = transform(image).unsqueeze(0)  # Resize to 1280x1280 and convert to tensor

        with torch.no_grad():
            predictions = model(input_tensor)  # Perform detection using Faster R-CNN

        # Apply IoU-based filtering
        if predictions:
            filtered_boxes, filtered_scores = filter_boxes_by_iou(
                predictions[0]['boxes'],
                predictions[0]['scores'],
                IOU_THRESHOLD
            )
            predictions[0]['boxes'] = filtered_boxes
            predictions[0]['scores'] = filtered_scores

        # Extract vehicle counts from predictions
        detected_counts[road] = extract_vehicle_counts(predictions)

    return detected_counts
