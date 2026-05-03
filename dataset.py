# ml/dataset.py
import torch
from torchvision import transforms
from PIL import Image
import pandas as pd

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2,0.02),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

LABEL_TO_IDX = {"negative":0,"neutral":1,"positive":2,"activated":2,"positive":2,"negative":0}

class ArtDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform or IMG_TRANSFORM

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        img = self.transform(img)
        lbl = row.get("label", "neutral")
        y = LABEL_TO_IDX.get(lbl.lower(), 1)
        return {"image": img, "label": int(y), "path": row["path"]}
