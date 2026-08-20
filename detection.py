import cv2
import numpy as np
import tf_keras as keras
from tf_keras.models import load_model
from tf_keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import io

# Load the models from disk
face_net = cv2.dnn.readNet(
    'models/deploy.prototxt.txt',
    'models/res10_300x300_ssd_iter_140000.caffemodel'
)
mask_net = load_model('models/mask_detector.model.h5')


def detect_masks_in_frame(frame, threshold: float = 0.5):
    """
    Detects faces in an image frame and classifies them as wearing a mask or not.
    Args:
        frame: A numpy array representing the image.
        threshold: Confidence threshold (0–1) used for Mask/No Mask decision.
    Returns:
        A tuple containing:
        - A list of detection results (dictionaries with 'box' and 'label').
        - The processed frame with bounding boxes drawn on it.
    """
    (h, w) = frame.shape[:2]

    # Construct a blob from the image
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300), (104.0, 177.0, 123.0)
    )

    # Pass the blob through the network and obtain the face detections
    face_net.setInput(blob)
    detections = face_net.forward()

    results = []

    # Loop over the detections
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        # Filter out weak detections by ensuring the confidence is greater than a threshold
        if confidence > 0.5:
            # Compute the (x, y)-coordinates of the bounding box for the object
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure the bounding boxes fall within the dimensions of the frame
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), (min(h - 1, endY)))

            # Extract the face ROI
            face = frame[startY:endY, startX:endX]
            if face.shape[0] == 0 or face.shape[1] == 0:
                continue

            # Preprocess for MobileNetV2
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = preprocess_input(face)
            face = np.expand_dims(face, axis=0)

            # Pass the face through the model to determine if the face has a mask or not
            (mask, withoutMask) = mask_net.predict(face)[0]
            mask = float(mask)
            withoutMask = float(withoutMask)

            # Decide label by higher probability
            if mask >= withoutMask:
                label = "Mask"
                label_prob = mask
            else:
                label = "No Mask"
                label_prob = withoutMask

            # Apply configurable threshold: if below, treat as No Mask
            if label_prob < threshold:
                label = "No Mask"

            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            label_text = f"{label}: {label_prob * 100:.2f}%"

            # Add to results list
            results.append({
                "box": {
                    "x": startX / w,
                    "y": startY / h,
                    "width": (endX - startX) / w,
                    "height": (endY - startY) / h
                },
                "label": label
            })

            # Draw label and bounding box
            cv2.putText(
                frame,
                label_text,
                (startX, startY - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2
            )
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    return results, frame


def process_image_from_bytes(image_bytes):
    """Helper to convert image bytes to a numpy array for processing."""
    pil_image = Image.open(io.BytesIO(image_bytes))
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    frame = np.array(pil_image)
    # Convert RGB to BGR for OpenCV
    frame = frame[:, :, ::-1].copy()
    return frame
