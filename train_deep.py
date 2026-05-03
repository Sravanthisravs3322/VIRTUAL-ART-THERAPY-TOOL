# ml/train_deep.py
"""
Train a classifier using transfer learning (timm model backbone) using dataset CSV.
Outputs model to ml/models/vat_model.pth
"""
import os, argparse, time, joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import timm
from dataset import ArtDataset
from ml.utils import compute_metrics, to_device

class VATModel(nn.Module):
    def __init__(self, backbone_name="resnet50", num_classes=3, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.head(f)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ArtDataset(args.csv, transform=None)
    # split
    n = len(ds)
    n_val = int(n * args.val_split)
    n_train = n - n_val
    train_set, val_set = torch.utils.data.random_split(ds, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False, num_workers=2)
    model = VATModel(backbone_name=args.backbone, num_classes=args.num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_metric = 0.0
    os.makedirs(args.out_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        preds, trues, probs_all = [], [], []
        t0 = time.time()
        for batch in train_loader:
            batch = to_device(batch, device)
            x = batch["image"]
            y = batch["label"]
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.item()))
            ps = torch.softmax(logits, dim=1).detach().cpu().numpy()
            preds.extend(ps.argmax(axis=1).tolist())
            trues.extend(y.detach().cpu().numpy().tolist())
            probs_all.extend(ps.tolist())
        train_metrics = compute_metrics(trues, preds, y_prob=probs_all)

        # val
        model.eval()
        v_preds, v_trues, v_probs = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                logits = model(batch["image"])
                ps = torch.softmax(logits, dim=1).cpu().numpy()
                v_preds.extend(ps.argmax(axis=1).tolist())
                v_trues.extend(batch["label"].cpu().numpy().tolist())
                v_probs.extend(ps.tolist())
        val_metrics = compute_metrics(v_trues, v_preds, y_prob=v_probs)
        elapsed = time.time()-t0
        print(f"E{epoch} loss={sum(losses)/len(losses):.4f} train_acc={train_metrics['accuracy']:.3f} val_acc={val_metrics['accuracy']:.3f} time={elapsed:.1f}s")
        # save best
        score = val_metrics.get("f1_macro", val_metrics.get("accuracy",0))
        if score > best_metric:
            best_metric = score
            torch.save({"model_state": model.state_dict(), "args": vars(args)}, os.path.join(args.out_dir, "vat_model.pth"))
            joblib.dump({"label_map": {"negative":0,"neutral":1,"positive":2}}, os.path.join(args.out_dir, "meta.joblib"))
            print("Saved best model.")
        scheduler.step()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out_dir", default="models")
    p.add_argument("--backbone", default="resnet50")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--val_split", type=float, default=0.15)
    p.add_argument("--num_classes", type=int, default=3)
    args = p.parse_args()
    train(args)
