#!/usr/bin/env python3
"""
FINAL Virtual Art Therapy Tool Backend (Flask + ML Model)
Fully merged version with:
- Image analysis (color, balance, symmetry, features)
- AI insight engine (mood_and_insights)
- ML model inference (ResNet50 or your trained model)
- Journal analysis
- DB storage
- Upload + Canvas endpoints
"""

import os
import io
import re
import json
import base64
import random
import sqlite3
import datetime
import traceback
import numpy as np
from typing import Tuple
from flask import Flask, request, jsonify, send_from_directory, g
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image, ImageFilter

# ------------------ ML MODEL LOADING ------------------
import joblib
import torch
from ml.infer_model import load_model, predict_image   # MUST exist in /ml/

# Path to trained model (after training_deep.py)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "ml", "models", "vat_model.pth")

MODEL = None
MODEL_META = None
try:
    if os.path.exists(MODEL_PATH):
        MODEL, MODEL_META = load_model(MODEL_PATH)
        print("🔥 Loaded VAT trained ML model.")
    else:
        print("⚠️ No trained model found. Using heuristic engine only.")
except Exception as e:
    print("❌ Model load failed:", e)


# ---------- Optional TextBlob ----------
try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except:
    HAS_TEXTBLOB = False


# ---------- Paths ----------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(BASE_DIR, "data.sqlite3")
os.makedirs(UPLOADS_DIR, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024


# ---------- Flask init ----------
app = Flask(__name__, static_folder=None)
CORS(app, resources={r"/api/*": {"origins": "*"}})


# ---------- DB helpers ----------
def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
    return db


def init_db():
    db = get_db()
    db.executescript("""
    CREATE TABLE IF NOT EXISTS journal(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS images(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        created_at TEXT NOT NULL,
        analysis_json TEXT
    );
    """)
    db.commit()


@app.teardown_appcontext
def close_connection(exc):
    db = getattr(g, "_database", None)
    if db:
        db.close()


# ===================== IMAGE DECODING HELPERS =====================
def _extract_base64_data(data_uri: str) -> bytes:
    if not data_uri:
        raise ValueError("Empty image data")
    if data_uri.startswith("data:"):
        _, b64 = data_uri.split(",", 1)
    else:
        b64 = data_uri
    b64 = re.sub(r"\s+", "", b64)
    return base64.b64decode(b64)


def _pil_from_bytes(b: bytes):
    return Image.open(io.BytesIO(b)).convert("RGB")


def _image_np(img: Image.Image, max_dim=1200):
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img)


# ===================== IMAGE FEATURE EXTRACTION =====================
def _dominant_colors_palette(pil_img, topk=6):
    try:
        p = pil_img.convert("P", palette=Image.ADAPTIVE, colors=topk)
        cols = p.getcolors(maxcolors=256 * 256)
        if not cols:
            return []
        palette = p.getpalette()
        cols = sorted(cols, key=lambda x: x[0], reverse=True)[:topk]
        out = []
        for count, idx in cols:
            rgb = palette[idx * 3: idx * 3 + 3]
            out.append({"r": rgb[0], "g": rgb[1], "b": rgb[2], "count": count})
        return out
    except:
        return []


def _hsv_histogram(pil_img, bins=16):
    hsv = pil_img.convert("HSV")
    arr = np.array(hsv)
    if arr.size == 0:
        return [0] * bins, 0, 0, 0
    h = arr[:, :, 0]
    s = arr[:, :, 1] / 255.0
    v = arr[:, :, 2] / 255.0
    hist, _ = np.histogram(h, bins=bins, range=(0, 255))
    hist = hist / hist.sum() if hist.sum() else hist
    return hist.tolist(), float(s.mean()), float(v.mean()), float(s.std())


def _contrast_std(np_img):
    lum = np_img.mean(axis=2) if np_img.ndim == 3 else np_img
    return float(np.std(lum) / 255.0)


def _symmetry_scores(pil_img):
    g = pil_img.convert("L").resize((128, 128))
    arr = np.array(g) / 255.0
    lr = 1 - np.abs(arr[:, :64] - np.fliplr(arr[:, 64:])).mean()
    tb = 1 - np.abs(arr[:64, :] - np.flipud(arr[64:, :])).mean()
    return float(np.clip(lr, 0, 1)), float(np.clip(tb, 0, 1))


def _quadrant_brightness(pil_img):
    g = pil_img.convert("L")
    w, h = g.size
    cx, cy = w // 2, h // 2
    arr = np.array(g) / 255.0
    Q = [
        arr[:cy, :cx].mean(),
        arr[:cy, cx:].mean(),
        arr[cy:, :cx].mean(),
        arr[cy:, cx:].mean(),
    ]
    return [float(x) for x in Q]


def _rgb_to_hsv_deg(rgb):
    r, g, b = [x / 255.0 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d == 0:
        h = 0
    elif mx == r:
        h = (60 * ((g - b) / d) + 360) % 360
    elif mx == g:
        h = 60 * ((b - r) / d) + 120
    else:
        h = 60 * ((r - g) / d) + 240
    s = 0 if mx == 0 else d / mx
    v = mx
    return h, s, v


def _color_emotion(hue, sat, val):
    h = hue % 360
    if 20 <= h <= 60:
        valence = 0.6; arousal = 0.6
    elif h <= 20 or h >= 300:
        valence = 0.05; arousal = 0.85
    elif 180 <= h <= 260:
        valence = -0.2; arousal = 0.25
    elif 90 <= h <= 150:
        valence = 0.3; arousal = 0.3
    else:
        valence = 0.05; arousal = 0.45

    # refinement
    valence += (sat - 0.5) * 0.4 + (val - 0.5) * 0.2
    arousal += (sat - 0.5) * 0.5 + (0.5 - val) * 0.3
    return float(np.clip(valence, -1, 1)), float(np.clip(arousal, 0, 1))


# ===================== ANALYSIS WRAPPER =====================
def analyze_image_bytes(b: bytes):
    pil = _pil_from_bytes(b)
    arr = _image_np(pil)

    brightness = arr.mean() / 255.0
    dominant = _dominant_colors_palette(pil)

    if dominant:
        rgb = (dominant[0]["r"], dominant[0]["g"], dominant[0]["b"])
    else:
        rgb = tuple(int(arr[:, :, i].mean()) for i in range(3))

    hue, sat, val = _rgb_to_hsv_deg(rgb)
    valence, arousal = _color_emotion(hue, sat, val)

    hist, mean_sat, mean_val, sat_std = _hsv_histogram(pil)
    contrast = _contrast_std(arr)
    gray = pil.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges_arr = np.array(edges) / 255.0
    edge_energy = edges_arr.mean()
    complexity = float((edges_arr > 0.12).sum() / edges_arr.size)

    symmetry_lr, symmetry_tb = _symmetry_scores(pil)
    quad = _quadrant_brightness(pil)

    return {
        "dominant_rgb": {"r": rgb[0], "g": rgb[1], "b": rgb[2]},
        "brightness": float(brightness),
        "valence_est": valence,
        "arousal_est": arousal,
        "contrast": float(contrast),
        "complexity": float(complexity),
        "edge_energy": float(edge_energy),
        "symmetry_lr": symmetry_lr,
        "symmetry_tb": symmetry_tb,
        "quadrant_brightness": quad,
        "color_variety": float(sat_std),
        "mean_saturation": float(mean_sat),
        "mean_value": float(mean_val),
        "hue": float(hue),
    }


# ===================== TEXT SENTIMENT =====================
def analyze_text_sentiment(text):
    if not text:
        return {"polarity": 0.0, "subjectivity": 0.0}

    if HAS_TEXTBLOB:
        try:
            tb = TextBlob(text)
            return {
                "polarity": float(tb.sentiment.polarity),
                "subjectivity": float(tb.sentiment.subjectivity),
            }
        except:
            pass

    # fallback lexicon
    pos = {"happy","joy","good","love","peace","calm","grateful","content"}
    neg = {"sad","cry","angry","stressed","depressed","anxious"}

    words = re.findall(r"\w+", text.lower())
    score = sum(1 if w in pos else -1 if w in neg else 0 for w in words)
    polarity = max(-1, min(1, score / max(1, len(words) * 0.25)))

    return {"polarity": polarity, "subjectivity": 0.5}


# ===================== INSIGHT ENGINE =====================
def mood_and_insights(analysis, journal=""):
    v = analysis["valence_est"]
    a = analysis["arousal_est"]
    b = analysis["brightness"]

    # mood label
    if v > 0.4:
        mood = "uplifted"
    elif v < -0.25:
        mood = "low"
    else:
        mood = "reflective"

    if a > 0.65:
        mood += " & activated"
    elif a < 0.35:
        mood += " & calm"

    if b < 0.35:
        mood += " (muted)"
    if b > 0.7:
        mood += " (bright)"

    # suggestions
    s = []
    if v < -0.2:
        s.append("Dark/low tones detected — consider grounding breathing or soft color shading.")
    if v > 0.3:
        s.append("Warm bright tones reflect positive emotion — explore what gave you that energy.")
    if a > 0.7:
        s.append("High activation — try slow repetitive strokes to reduce tension.")
    if a < 0.3:
        s.append("Low energy — try dynamic strokes to activate expression.")
    if not s:
        s.append("Try describing one object or emotion represented in your drawing.")

    # journal mix
    t = analyze_text_sentiment(journal)
    if journal and t["polarity"] < -0.2:
        s.append("Your journal sounds heavy — consider writing one hopeful detail.")

    # mood score
    score = float(round((v + (0.5 - abs(0.5 - a))), 3))

    return {
        "mood": mood,
        "suggestions": s,
        "reasons": [],
        "mood_score": score,
        "text_sentiment": t,
    }


# ===================== ROUTES =====================

@app.route("/", methods=["GET"])
def root():
    fp = os.path.join(FRONTEND_DIR, "index.html")
    return send_from_directory(FRONTEND_DIR, "index.html") if os.path.exists(fp) else "Frontend missing."


@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename):
    path = os.path.join(FRONTEND_DIR, filename)
    return send_from_directory(FRONTEND_DIR, filename) if os.path.exists(path) else "Not found", 404


@app.route("/api/analyze", methods=["POST"])
def analyze_canvas():
    try:
        data = request.get_json(force=True)
    except:
        return jsonify({"error": "Invalid JSON"}), 400

    # decode image
    try:
        b = _extract_base64_data(data["image"])
    except Exception as e:
        return jsonify({"error": "Image decode failed"}), 400

    if len(b) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Image too large"}), 400

    # ANALYZE FEATURES
    analysis = analyze_image_bytes(b)

    journal_text = (data.get("journal") or "").strip()
    insights = mood_and_insights(analysis, journal_text)
    mood_label = insights["mood"]
    suggestions = insights["suggestions"]
    mood_score = insights["mood_score"]

    # ------------------ ML MODEL INFERENCE ------------------
    model_insights = []
    if MODEL is not None:
        try:
            pil = _pil_from_bytes(b)
            pred, probs = predict_image(MODEL, pil)
            idx_to_label = {v: k for k, v in MODEL_META["label_map"].items()}
            label = idx_to_label.get(pred, str(pred))
            conf = float(probs[pred])

            reason = f"ML model predicts '{label}' (confidence {conf:.2f})."

            model_insights.append({
                "label": label,
                "confidence": conf,
                "reason": reason
            })

            if conf >= 0.70:
                mood_label = label
                suggestions = [reason] + suggestions

        except Exception as e:
            print("ML inference failed:", e)


    # SAVE IMAGE TO DATABASE
    try:
        fname = f"canvas_{int(datetime.datetime.utcnow().timestamp()*1000)}.png"
        with open(os.path.join(UPLOADS_DIR, fname), "wb") as f:
            f.write(b)
        db = get_db()
        db.execute("INSERT INTO images(filename,created_at,analysis_json) VALUES (?,?,?)",
                   (fname, datetime.datetime.utcnow().isoformat(), json.dumps(analysis)))
        db.commit()
    except:
        traceback.print_exc()

    # return response
    return jsonify({
        "message": suggestions[0] if suggestions else "No suggestion",
        "mood": mood_label,
        "analysis": analysis,
        "suggestions": suggestions,
        "mood_score": mood_score,
        "model_insights": model_insights
    })


@app.route("/api/journal", methods=["POST"])
def add_journal():
    try:
        data = request.get_json(force=True)
    except:
        return jsonify({"error": "invalid json"}), 400

    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text"}), 400

    created_at = datetime.datetime.utcnow().isoformat()
    db = get_db()
    cur = db.execute("INSERT INTO journal(text,created_at) VALUES(?,?)",
                     (text, created_at))
    db.commit()

    return jsonify({
        "status": "ok",
        "entry": {"id": cur.lastrowid, "text": text, "date": created_at},
        "sentiment": analyze_text_sentiment(text)
    })


@app.route("/api/journal", methods=["GET"])
def list_journal():
    db = get_db()
    rows = db.execute("SELECT id,text,created_at FROM journal ORDER BY id DESC").fetchall()
    return jsonify([{"id": r["id"], "text": r["text"], "date": r["created_at"]} for r in rows])


# ---------- INIT ----------
with app.app_context():
    init_db()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 4000))
    print(f"🚀 Starting Virtual Art Therapy Backend on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=True)
