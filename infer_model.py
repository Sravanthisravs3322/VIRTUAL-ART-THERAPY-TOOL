# ml/infer_model.py
import os, torch, joblib
from PIL import Image
from torchvision import transforms
from train_deep import VATModel

TRANS = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

def load_model(model_path):
    meta = joblib.load(os.path.join(os.path.dirname(model_path), "meta.joblib"))
    checkpoint = torch.load(model_path, map_location="cpu")
    args = checkpoint.get("args", {})
    model = VATModel(backbone_name=args.get("backbone","resnet50"), num_classes=args.get("num_classes",3))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, meta

def predict_image(model, img_pil):
    x = TRANS(img_pil).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
        pred = int(np.argmax(probs))
    return pred, probs
