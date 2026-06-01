import os
import cv2
import time
import csv
from datetime import datetime
from threading import Thread, Lock
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

print("⏳ Initializing Microgreen Agri-AI PyTorch Cascade Engine...")

# ══════════════════════════════════════════════════════════════
# 1. PYTORCH CHECKPOINT ASSET MAPPING
# ══════════════════════════════════════════════════════════════
# Targets your production trained weights folder directly
WEIGHTS_DIR = r"./trained_weights"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Universal MobileNetV2 input transformation layers
inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

csv_lock = Lock()
CSV_FILE_PATH = "data/telemetry_history.csv"

if not os.path.exists("data"):
    os.makedirs("data")

if not os.path.exists(CSV_FILE_PATH):
    with open(CSV_FILE_PATH, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Family", "Subtype", "Disease", "Confidence", "Disease_Conf"])

# Helper function to dynamically pull classification models into memory on demand
def predict_with_pytorch_model(model_prefix, pil_image):
    weights_path = os.path.join(WEIGHTS_DIR, f"{model_prefix}_mobilenet.pt")
    if not os.path.exists(weights_path):
        return "Unknown", 0.0
        
    # Read individual specific weights structure dynamically
    checkpoint = torch.load(weights_path, map_location=DEVICE)
    class_names = checkpoint['classes']
    num_classes = len(class_names)
    
    # Rebuild structural shell blueprint
    try:
        model = models.mobilenet_v2(weights=None)
    except TypeError:
        model = models.mobilenet_v2(pretrained=False)
        
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    
    # Run Tensor forward pass calculation
    input_tensor = inference_transforms(pil_image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    return class_names[predicted_idx.item()], confidence.item() * 100

# ══════════════════════════════════════════════════════════════
# 2. SEQUENTIAL CASCADE INFERENCE PIPELINE INTERFACE
# ══════════════════════════════════════════════════════════════
def predict_all(image_path):
    """
    Completely mimics your legacy YOLO pipeline structure, accepting an image path,
    but executes the logic using your 9-model hierarchical PyTorch cascade.
    """
    if not os.path.exists(image_path):
        return {
            "family": "Unknown", "subtype": "N/A", "disease": "Healthy",
            "confidence": 0.0, "disease_conf": 0.0
        }

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image matrix layout at: {image_path}")

    # Convert hardware frame matrix arrays from OpenCV BGR layout to PIL RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(img_rgb)

    output = {
        "family": "Unknown",
        "subtype": "N/A",
        "disease": "Healthy",
        "confidence": 0.0,
        "disease_conf": 0.0
    }

    try:
        # Step 1: Query the Root Classifier
        family_class, family_conf = predict_with_pytorch_model("family", pil_image)
        
        if family_class != "Unknown":
            output["family"] = family_class
            output["confidence"] = family_conf
            
            # Format target string index prefix layout (e.g., "Mustard" -> "mustard")
            target_prefix = family_class.lower()
            
            # Step 2: Route dynamically directly to specific specialists
            subtype_class, subtype_conf = predict_with_pytorch_model(f"{target_prefix}_subtype", pil_image)
            disease_class, disease_conf = predict_with_pytorch_model(f"{target_prefix}_disease", pil_image)
            
            output["subtype"] = subtype_class
            output["disease"] = disease_class
            output["disease_conf"] = disease_conf

    except Exception as e:
        print(f"⚠️ [CASCADE CORE ENGINE FAULT]: {str(e)}")

    return output

# ══════════════════════════════════════════════════════════════
# 3. BACKGROUND UTILITY FILING LOGGERS
# ══════════════════════════════════════════════════════════════
def log_inference_to_csv(data_payload):
    def worker():
        with csv_lock:
            try:
                with open(CSV_FILE_PATH, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        data_payload.get("family"),
                        data_payload.get("subtype"),
                        data_payload.get("disease"),
                        f"{data_payload.get('confidence'):.2f}",
                        f"{data_payload.get('disease_conf'):.2f}"
                    ])
            except Exception as error:
                print(f"⚠️ [CSV WRITER ERROR]: Thread calculation interrupted: {str(error)}")

    Thread(target=worker).start()

def archive_processed_frame(input_path, analytical_output):
    try:
        frame = cv2.imread(input_path)
        if frame is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder = "data/snapshots"
            if not os.path.exists(folder):
                os.makedirs(folder)
            cv2.imwrite(f"{folder}/snap_{stamp}_{analytical_output.get('family')}.jpg", frame)
    except Exception as e:
        print(f"⚠️ [SNAPSHOT LOGGER EXCEPTION]: Failed to clone data frame matrix: {str(e)}")

print("✨ --- PyTorch Cascade Inference Engine Fully Armed ---")