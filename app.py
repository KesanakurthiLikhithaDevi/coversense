"""CoverSense API.  Run:  python app.py   (needs best_model_grouped.pth next to this file)
Endpoints:
  POST /api/predict  (multipart field 'image') -> top-3 genre groups
  POST /api/similar  (multipart field 'image') -> visually similar covers, max 3 per genre (TellTale-style diversity cap)
  GET  /api/cover?path=...                     -> serves an indexed cover image
  GET  /api/health
"""
import os
import io
import numpy as np
import torch
from flask import Flask, request, jsonify, send_file
from PIL import Image
from model_utils import load_checkpoint, embed_fn

CKPT = os.environ.get("COVERSENSE_CKPT") or next((f for f in ("coversense_model.pt", "best_model_grouped.pth") if os.path.exists(f)), "best_model_grouped.pth")
INDEX = os.environ.get("COVERSENSE_INDEX", "index.npz")
DIVERSITY_CAP = 3   # same rule as TellTale: at most 3 books per genre in a list
TOP_K = 9

device = "cuda" if torch.cuda.is_available() else "cpu"
model, backbone, idx_to_class, tfm = load_checkpoint(CKPT, device)
embed = embed_fn(model, backbone)

index = None
if os.path.exists(INDEX):
    d = np.load(INDEX, allow_pickle=True)
    index = {"emb": d["emb"], "paths": d["paths"], "groups": d["groups"]}
    INDEXED = set(index["paths"].tolist())

app = Flask(__name__)


@app.get("/")
def home():
    return send_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))


@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


def read_image():
    f = request.files.get("image")
    if f is None:
        return None
    try:
        return Image.open(io.BytesIO(f.read())).convert("RGB")
    except Exception:
        return None


@app.get("/api/health")
def health():
    return jsonify(ok=True, backbone=backbone, classes=list(idx_to_class.values()), index_loaded=index is not None)


@app.post("/api/predict")
def predict():
    img = read_image()
    if img is None:
        return jsonify(error="Send an image file in field 'image'"), 400
    with torch.no_grad():
        probs = torch.softmax(model(tfm(img).unsqueeze(0).to(device)), dim=1)[0].cpu()
    top = torch.topk(probs, k=min(3, len(idx_to_class)))
    return jsonify(predictions=[{"group": idx_to_class[int(i)], "probability": float(p)} for p, i in zip(top.values, top.indices)])


@app.post("/api/similar")
def similar():
    if index is None:
        return jsonify(error="No index.npz found. Run build_index.py first."), 404
    img = read_image()
    if img is None:
        return jsonify(error="Send an image file in field 'image'"), 400
    with torch.no_grad():
        v = embed(tfm(img).unsqueeze(0).to(device)).cpu().numpy()[0]
    v = v / (np.linalg.norm(v) + 1e-9)
    sims = index["emb"] @ v
    out, per_group = [], {}
    for i in np.argsort(-sims):
        g = str(index["groups"][i])
        if per_group.get(g, 0) >= DIVERSITY_CAP:
            continue
        per_group[g] = per_group.get(g, 0) + 1
        out.append({"path": str(index["paths"][i]), "group": g, "similarity": float(sims[i])})
        if len(out) >= TOP_K:
            break
    return jsonify(similar=out)


@app.get("/api/cover")
def cover():
    p = request.args.get("path", "")
    if index is None or p not in INDEXED:   # only serve files that are in the index
        return jsonify(error="not found"), 404
    return send_file(p)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
