# ml/dataset_builder.py
"""
Combine multiple art/sketch datasets into a unified folder + CSV with labels.
Place all raw datasets under data/raw/ as:
 - data/raw/artemis/
 - data/raw/quickdraw/
 - data/raw/wikiart/
Then run this script to build a training CSV mapping image_path -> label.
Labels: we use coarse classes: 'positive','neutral','negative' (you can extend)
"""
import os, csv, json, argparse, random
from pathlib import Path
from PIL import Image

COARSE_MAP = {
    # for ArtEmis-like emotional labels -> coarse mapping; edit as needed
    "joy": "positive", "amusement":"positive", "awe":"positive",
    "sadness":"negative", "anger":"negative", "disgust":"negative", "fear":"negative",
    "neutral":"neutral"
}

def scan_folder(folder, ext={"jpg","jpeg","png","webp"}):
    out=[]
    for p in Path(folder).rglob("*"):
        if p.suffix.lower().lstrip(".") in ext:
            out.append(str(p.resolve()))
    return out

def build(args):
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows=[]
    # 1) ArtEmis: expects folder with `annotations.jsonl` or similar
    ae_dir = Path(args.artemis_dir)
    if ae_dir.exists():
        # Look for annotation file
        ann = ae_dir / "annotations.jsonl"
        if ann.exists():
            print("Loading ArtEmis annotations...")
            with open(ann, "r", encoding="utf8") as fh:
                for line in fh:
                    j = json.loads(line)
                    img_path = ae_dir / j["img"]
                    emo = j.get("emotion", "neutral").lower()
                    coarse = COARSE_MAP.get(emo, "neutral")
                    rows.append({"path": str(img_path.resolve()), "label": coarse})
        else:
            # fallback: add all images as neutral if no annotation
            for p in scan_folder(ae_dir):
                rows.append({"path": p, "label": "neutral"})
    # 2) QuickDraw: maps categories to coarse labels by heuristics
    qd_dir = Path(args.quickdraw_dir)
    if qd_dir.exists():
        print("Scanning QuickDraw sketches...")
        for sub in qd_dir.iterdir():
            if sub.is_dir():
                name = sub.name.lower()
                label = "neutral"
                if any(w in name for w in ("happy","smile","sun")): label="positive"
                if any(w in name for w in ("tomb","skull","grave","sad")): label="negative"
                for p in scan_folder(sub):
                    rows.append({"path": p, "label": label})
    # 3) WikiArt: if you have emotion tags or styles, map to coarse
    wa_dir = Path(args.wikiart_dir)
    if wa_dir.exists():
        print("Scanning WikiArt images...")
        for p in scan_folder(wa_dir):
            rows.append({"path": p, "label": "neutral"})
    # 4) Add your app uploads (optional)
    uploads = Path(args.uploads_dir)
    if uploads.exists():
        for p in scan_folder(uploads):
            rows.append({"path": p, "label": "neutral"})
    # optionally shuffle and write CSV
    random.shuffle(rows)
    with open(out_csv, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path","label"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {len(rows)} rows to {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artemis_dir", default="data/raw/artemis")
    p.add_argument("--quickdraw_dir", default="data/raw/quickdraw")
    p.add_argument("--wikiart_dir", default="data/raw/wikiart")
    p.add_argument("--uploads_dir", default="../backend/uploads")
    p.add_argument("--out_csv", default="data/unified_labels.csv")
    args = p.parse_args()
    build(args)
