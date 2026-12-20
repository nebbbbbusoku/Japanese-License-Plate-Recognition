"""Field-specific accuracy voting. No OCR confidence enters the weights."""
import json
import math
from collections import defaultdict
from pathlib import Path
import unicodedata

METHODS = ("gray", "clahe", "binary")
WEIGHTS = Path(__file__).resolve().parents[1] / "config" / "weights.json"


def normalize(key, text):
    value = unicodedata.normalize("NFKC", text).strip()
    if key == "plate_num":
        value = value.replace("-", "").replace("・", "")
    return value


def load_weights(path=WEIGHTS):
    data = json.loads(path.read_text(encoding="utf8"))
    if data["split"] != "valid":
        raise ValueError("Expected validation split weights")
    result = {}
    for key in ("area", "class_num", "kana", "plate_num"):
        row = data["fields"][key]
        if row["total"] <= 0 or not all(0 <= row["correct"][m] <= row["total"] for m in METHODS):
            raise ValueError(f"Invalid counts for {key}")
        result[key] = {m: row["correct"][m] / row["total"] for m in METHODS}
    return result


def vote(key, predictions, weights, default):
    groups = defaultdict(list)
    for method in METHODS:
        text, score = predictions[method]
        candidate = normalize(key, text)
        if candidate and weights[method] > 0:
            groups[candidate].append(method)
    totals = {c: sum(weights[m] for m in group) for c, group in groups.items()}
    if not totals:
        return ("", 0.0), 0.0, True
    high = max(totals.values())
    tied = [c for c in totals if math.isclose(totals[c], high)]
    preferred = normalize(key, predictions[default][0])
    winner = preferred if preferred in tied else tied[0]
    # Preserve an actual OCR string (including punctuation) for display/export.
    methods = groups[winner]
    representative = max(methods, key=lambda m: (weights[m], m == default))
    uncertain = len(tied) > 1 or len(methods) < 2
    return tuple(predictions[representative]), high / sum(totals.values()), uncertain
