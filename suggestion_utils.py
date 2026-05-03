"""
Richer mood classification and suggestion engine for Virtual Art Therapy.

Replaces/extends the earlier simpler helper to:
- Use more image signals (valence/arousal, brightness, saturation, colorfulness,
  edge_energy, complexity, balance) and optional text polarity to influence results.
- Produce a wider set of mood labels (calm, content, excited, anxious, sad, reflective, peaceful, agitated).
- Compute soft scores for each mood and return the highest scoring mood.
- Produce varied, prioritized suggestions chosen deterministically by score so different artworks
  produce different results (no pure random, so results reproducible).
- Return human-readable reasons that explain which features influenced the result.

Drop this file into backend/suggestion_utils.py and ensure backend/app.py imports
mood_and_insights from here (the app already uses it if present).
"""

from typing import Dict, Any, List, Tuple
import math
import numpy as np

# --- Suggestion banks per mood (expandable) ---
_SUGGESTIONS = {
    "calm": [
        "Take 5 slow breaths and notice the sensations in your body.",
        "Reflect on one small detail in your drawing that felt peaceful.",
        "Try a slow study: focus on one area and gently add subtle texture.",
        "Keep this calm state: draw with soft strokes for 10 minutes without judgment."
    ],
    "content": [
        "Write three things you appreciate from today, then make small sketches of them.",
        "Enhance a small area with a warm accent color and observe how it feels.",
        "Share this positive piece with someone you trust if you feel comfortable.",
        "Try a gratitude mini-drawing: capture something tiny that felt good."
    ],
    "excited": [
        "Make 3 quick spontaneous sketches to channel energy into form.",
        "Use bold warm strokes to celebrate the feeling; then take three deep breaths.",
        "Try alternating very fast and very slow marks to explore the energy.",
        "Turn this energy into a short series of small artworks (3–5 pieces)."
    ],
    "anxious": [
        "Do a 3–5 minute grounding breathing exercise (4s inhale / 6s exhale).",
        "Use slow repetitive shading with muted colors to calm activation.",
        "Take a short walk and notice small sensations before returning to draw.",
        "If distress persists, consider talking to a friend or a professional."
    ],
    "sad": [
        "Try drawing three small bright elements (flowers, light) to gently lift mood.",
        "Write a single sentence about what this piece allowed you to notice.",
        "Do a 2-minute body-scan to notice physical sensations and breathe.",
        "If sadness is persistent, reach out to someone you trust or a professional."
    ],
    "reflective": [
        "Write a short prompt: 'What surprised me about making this piece?' then sketch the answer.",
        "Observe three formal qualities (color, balance, stroke) and write one sentence about each.",
        "Try a small iterative change: alter one color and notice how it affects the mood.",
    ],
    "peaceful": [
        "Spend 10 minutes expanding a tiny calm motif and focus on slow marks.",
        "Use very soft, low-contrast colors and practice mindful attention to the brush.",
        "Capture 3 sensory words (sound, touch, smell) that pair with the artwork."
    ],
    "agitated": [
        "Shift to slower, circular strokes in muted tones to dissipate tension.",
        "Try squeezing a stress ball for 30 seconds, then return to shading slowly.",
        "Alternate 1 minute of expressive strokes with 1 minute of breath-focused drawing."
    ]
}

# Generic fallback suggestions
_GENERIC_SUGGESTIONS = [
    "Name three things you notice in the artwork to externalize feelings.",
    "Try journaling for 5 minutes about what came up while creating the piece.",
    "Take three deep breaths and observe any body sensations before returning to the art.",
    "If you'd like support, consider sharing this with a trusted person."
]

# --- Utilities ---
def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def _colorfulness_from_rgb(dom_rgb: Dict[str, int]) -> float:
    # Simple colorfulness metric: normalized spread of r,g,b around mean
    try:
        r = dom_rgb.get("r", 0)
        g = dom_rgb.get("g", 0)
        b = dom_rgb.get("b", 0)
        vals = np.array([r, g, b], dtype=float)
        if np.all(vals == 0):
            return 0.0
        # std / mean scaled to 0..1
        std = float(vals.std())
        mean = float(vals.mean()) + 1e-9
        cf = std / mean
        # normalize with a soft cap
        return _clamp01(cf / 0.6)
    except Exception:
        return 0.0

def _avg_saturation(analysis: Dict[str, Any]) -> float:
    # analysis may include "mean_saturation" (0..1) or "mean_value". fallback 0.5
    return float(analysis.get("mean_saturation", 0.5))

# --- Core scoring & reasoning function ---
def _compute_feature_signals(analysis: Dict[str, Any], text_polarity: float = 0.0) -> Dict[str, float]:
    """
    Normalize and produce core signals:
      - valence_n: -1..1 (image valence adjusted by text)
      - arousal: 0..1
      - brightness: 0..1
      - edge: 0..1
      - complexity: 0..1
      - balance: 0..1 (0 = center, 1 = off-center)
      - colorfulness: 0..1
      - saturation: 0..1
    """
    v = float(analysis.get("valence_est", 0.0))  # -1..1
    # bias valence slightly by text polarity (-1..1), alpha around 0.25
    v = v * 0.8 + float(text_polarity) * 0.2
    ar = _clamp01(float(analysis.get("arousal_est", 0.5)))
    brightness = _clamp01(float(analysis.get("brightness", 0.5)))
    edge = _clamp01(float(analysis.get("edge_energy", 0.5)))
    complexity = _clamp01(float(analysis.get("complexity", 0.5)))
    balance = _clamp01(float(analysis.get("balance", 0.5)))
    colorfulness = _colorfulness_from_rgb(analysis.get("dominant_rgb", {}))
    saturation = _avg_saturation(analysis)
    return {
        "valence": float(v),
        "arousal": float(ar),
        "brightness": float(brightness),
        "edge": float(edge),
        "complexity": float(complexity),
        "balance": float(balance),
        "colorfulness": float(colorfulness),
        "saturation": float(saturation)
    }

def _reason_chain(signals: Dict[str, float], analysis: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    # color temperature hint
    dom = analysis.get("dominant_rgb") or {}
    if isinstance(dom, dict):
        r, g, b = dom.get("r", 0), dom.get("g", 0), dom.get("b", 0)
        if (r + g + b) > 0:
            if r > g + 18 and r > b + 18:
                reasons.append("dominant warm/red tones")
            elif b > r + 12 and b > g + 12:
                reasons.append("dominant cool/blue tones")
            else:
                reasons.append("neutral or mixed tones")
    # brightness
    if signals["brightness"] < 0.33:
        reasons.append("low overall brightness")
    elif signals["brightness"] > 0.72:
        reasons.append("high overall brightness")
    # saturation & colorfulness
    if signals["saturation"] > 0.6 or signals["colorfulness"] > 0.45:
        reasons.append("vivid / colorful palette")
    # edges & complexity
    if signals["edge"] > 0.6:
        reasons.append("strong, energetic strokes")
    elif signals["edge"] < 0.18:
        reasons.append("soft or minimal strokes")
    if signals["complexity"] > 0.55:
        reasons.append("high visual complexity")
    elif signals["complexity"] < 0.25:
        reasons.append("simple / minimal composition")
    # balance
    if signals["balance"] > 0.45:
        reasons.append("off-center composition")
    else:
        reasons.append("balanced composition")
    return reasons

# --- Mood scoring ---
_MOOD_LIST = ["calm", "content", "excited", "anxious", "sad", "reflective", "peaceful", "agitated"]

def _score_moods(signals: Dict[str, float]) -> Dict[str, float]:
    """
    Compute soft scores for each mood (0..1). These are handcrafted but blended continuously.
    Returns dictionary mood -> score.
    """
    v = signals["valence"]     # -1..1
    ar = signals["arousal"]    # 0..1
    b = signals["brightness"]
    edge = signals["edge"]
    comp = signals["complexity"]
    color = signals["colorfulness"]
    sat = signals["saturation"]

    scores = {}

    # Calm: positive valence, low arousal, moderate brightness, low edge
    calm = 0.0
    if v > 0:
        calm += (v) * 0.6
    calm += (1 - ar) * 0.4
    calm += (1 - edge) * 0.2
    scores["calm"] = _clamp01(calm)

    # Content: positive valence, moderate arousal, colorfulness helps
    content = 0.0
    if v > 0:
        content += v * 0.6
    content += (ar * 0.3)
    content += color * 0.2
    scores["content"] = _clamp01(content)

    # Excited: high valence and high arousal, vivid colors and edges
    excited = 0.0
    excited += max(0.0, v) * 0.5
    excited += ar * 0.6
    excited += color * 0.25
    excited += edge * 0.2
    scores["excited"] = _clamp01(excited)

    # Anxious: negative valence and high arousal, high edge/complexity
    anxious = 0.0
    anxious += max(0.0, -v) * 0.6
    anxious += ar * 0.6
    anxious += edge * 0.25
    anxious += comp * 0.15
    scores["anxious"] = _clamp01(anxious)

    # Sad: negative valence & low arousal & low brightness
    sad = 0.0
    sad += max(0.0, -v) * 0.7
    sad += (1 - ar) * 0.25
    sad += (1 - b) * 0.25
    scores["sad"] = _clamp01(sad)

    # Reflective: neutral valence, moderate-low arousal, higher balance, complexity -> introspection
    reflective = 0.0
    reflective += (1 - abs(v)) * 0.4
    reflective += (1 - ar) * 0.25
    reflective += comp * 0.25
    reflective += (1 - color) * 0.15
    scores["reflective"] = _clamp01(reflective)

    # Peaceful: positive valence, low arousal, low edge, balanced composition
    peaceful = 0.0
    peaceful += max(0.0, v) * 0.5
    peaceful += (1 - ar) * 0.5
    peaceful += (1 - edge) * 0.3
    scores["peaceful"] = _clamp01(peaceful)

    # Agitated: mixed signals with high edge/complexity but valence not strongly positive
    agitated = 0.0
    agitated += edge * 0.6
    agitated += comp * 0.3
    agitated += max(0.0, -v) * 0.1
    agitated += ar * 0.2
    scores["agitated"] = _clamp01(agitated)

    # Normalize scores to sum to 1-ish (softmax-like) to allow comparison
    arr = np.array([scores[m] for m in _MOOD_LIST], dtype=float)
    # add small epsilon then softmax
    ex = np.exp(arr * 3.0)  # sharpen
    probs = ex / (np.sum(ex) + 1e-9)
    final = {m: float(probs[i]) for i, m in enumerate(_MOOD_LIST)}
    return final

# --- Suggestion selection ---
def _select_suggestions(mood: str, signals: Dict[str, float], analysis: Dict[str, Any], top_k: int = 3) -> List[str]:
    """
    Deterministically select the most relevant suggestions for the mood.
    We score suggestions by simple heuristics so different inputs produce different top picks.
    """
    bank = _SUGGESTIONS.get(mood, []) + _GENERIC_SUGGESTIONS
    scored: List[Tuple[float, str]] = []
    # feature weights to bias certain suggestions
    for i, s in enumerate(bank):
        score = 0.0
        # base preference: earlier items in bank are slightly preferred
        score += (len(bank) - i) * 0.05
        # if suggestion mentions "breath" and arousal high -> upweight
        if "breath" in s.lower() and signals["arousal"] > 0.55:
            score += 0.4
        if "slow" in s.lower() and signals["edge"] > 0.5:
            score += 0.3
        if "bright" in s.lower() and signals["brightness"] < 0.45:
            score += 0.25
        if "share" in s.lower() and signals["valence"] > 0.2:
            score += 0.2
        # color-based nudges
        if ("warm" in s.lower() or "warmth" in s.lower()) and signals["colorfulness"] > 0.4:
            score += 0.15
        # minimal suggestion penalty if composition is very balanced and calm
        if mood in ("calm", "peaceful") and "breath" in s.lower():
            score += 0.05
        scored.append((score, s))
    # sort descending by score and pick top_k unique
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = []
    for sc, s in scored:
        if s not in picked:
            picked.append(s)
        if len(picked) >= top_k:
            break
    # ensure always at least 2 suggestions
    if len(picked) < 2:
        for s in _GENERIC_SUGGESTIONS:
            if s not in picked:
                picked.append(s)
            if len(picked) >= 2:
                break
    return picked

# --- Public API ---
def mood_and_insights(analysis: Dict[str, Any], journal_text: str = "") -> Dict[str, Any]:
    """
    Given the low-level `analysis` dict (from analyze_image_bytes) and optional journal_text,
    return a rich insight dict:
      {
       "mood": str,
       "mood_score": float (0..1 confidence),
       "reasons": [str],
       "suggestions": [str],
       "detail": { ... normalized signals ... }
      }
    """
    # compute text polarity if available from a simple lexicon: assume input not pre-analyzed
    text_polarity = 0.0
    if journal_text:
        # tiny lexicon, not authoritative
        words = [w.lower() for w in journal_text.split()]
        pos = {"happy","joy","good","love","excited","peace","calm","safe","grateful","optimistic","content"}
        neg = {"sad","angry","hate","depressed","anxious","upset","lonely","stressed","fear","worried"}
        score = 0
        for w in words:
            if w in pos: score += 1
            if w in neg: score -= 1
        if len(words) > 0:
            text_polarity = max(-1.0, min(1.0, score / max(1.0, len(words) * 0.25)))

    signals = _compute_feature_signals(analysis, text_polarity=text_polarity)
    reasons = _reason_chain(signals, analysis)
    mood_scores = _score_moods(signals)

    # pick top mood and its soft score
    mood = max(mood_scores.items(), key=lambda kv: kv[1])[0]
    mood_score = float(mood_scores.get(mood, 0.0))

    # Select suggestions relevant to mood and signals
    suggestions = _select_suggestions(mood, signals, analysis, top_k=3)

    # add a contextual "action" suggestion if composition heavy/off-center
    if signals["balance"] > 0.5:
        suggestions.append("Try centering a small focal element to explore how balance affects mood.")
    # add last-resort breath exercise to the end if arousal high and not already present
    if signals["arousal"] > 0.65 and not any("breath" in s.lower() for s in suggestions):
        suggestions.insert(0, "Take a 3-minute breathing exercise (4s inhale, 6s exhale).")

    # deduplicate while keeping order
    seen = set()
    final_suggestions = []
    for s in suggestions:
        if s not in seen:
            final_suggestions.append(s)
            seen.add(s)

    result = {
        "mood": mood,
        "mood_score": round(mood_score, 3),
        "reasons": reasons,
        "suggestions": final_suggestions,
        "detail": signals,
        "text_polarity": round(text_polarity, 3)
    }
    return result