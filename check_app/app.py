import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import gradio as gr

from torchvision.models import resnet18, ResNet18_Weights

NUM_CLASSES = 2
CLASS_NAMES = ["Normal", "Pneumonia"]  # Negative, Positive (adjust according to your training label order)

def load_model(weights_path: str):
    model = resnet18(weights=None)  # If you used a custom model during training, replace with your class
    # Replace the last layer
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, NUM_CLASSES)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

model = load_model("../Trained_model_best_model/resnet18_best_model_lr0.001_epoch11_20250811_212430.pth")

# Below is ImageNet standard, if you used different mean/std during training, change to yours
preprocess = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],  
                 std=[0.229, 0.224, 0.225]),
])

def predict(img: Image.Image):
    x = preprocess(img).unsqueeze(0)  # [1,C,H,W]
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1).squeeze(0).tolist()
    # Return label and confidence
    pred_idx = int(torch.tensor(probs).argmax().item())
    label = CLASS_NAMES[pred_idx]
    # English label
    en = "Normal (Negative)" if label == "Normal" else "Pneumonia (Positive)"
    other = "Pneumonia (Positive)" if label != "Pneumonia" else "Normal (Negative)"
    return {f"{en}": probs[pred_idx],
            f"{other}": max(1e-6, 1 - probs[pred_idx])}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Drag or upload chest X-ray image"),
    outputs=gr.Label(num_top_classes=2, label="Prediction Result"),
    title="Pneumonia X-ray Classification Demo",
    description="For educational demonstration only, not for medical diagnosis."
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
