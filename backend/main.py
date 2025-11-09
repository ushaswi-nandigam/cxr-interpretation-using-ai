from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import models, transforms
from PIL import Image
import io, time, json

app = FastAPI(title="Chest X-Ray Disease Detector", version="1.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- CONFIG ----------------
MODEL_PATH = "./models/densenet_model.pth"
classes = ["NORMAL", "PNEUMONIA", "TUBERCULOSIS"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
def load_model():
    try:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
    except Exception:
        model = models.densenet121(pretrained=True)

    in_features = model.classifier.in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Linear(in_features, 256),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.4),
        torch.nn.Linear(256, len(classes))
    )

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

# ---------------- TRANSFORMS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- ROUTES ----------------
@app.get("/")
def root():
    return {"message": "Chest X-Ray Disease Detector API is running."}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": True,
        "classes": classes
    }

@app.get("/model_info")
def model_info():
    return {
        "architecture": "DenseNet-121",
        "framework": "PyTorch",
        "pretrained": "ImageNet",
        "num_classes": len(classes),
        "classes": classes
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    start_time = time.time()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
    inference_time = round(time.time() - start_time, 3)

    confidence, pred_idx = torch.max(probs, dim=0)
    result = {
        "predicted_class": classes[pred_idx.item()],
        "confidence": round(confidence.item(), 4),
        "probabilities": {classes[i]: round(p, 4) for i, p in enumerate(probs.tolist())},
        "model_used": "DenseNet-121",
        "inference_time": inference_time
    }
    return result

@app.post("/batch_predict")
async def batch_predict(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, pred_idx = torch.max(probs, dim=0)

        results.append({
            "filename": file.filename,
            "predicted_class": classes[pred_idx.item()],
            "confidence": round(confidence.item(), 4)
        })

    return {"results": results}
