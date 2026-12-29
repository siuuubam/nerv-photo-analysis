"""
trained_head.py

Loads the classifier trained by build_detector.py (ai_detector_head.joblib) and offers it as a
THIRD opinion next to the two existing AI detectors.

If ai_detector_head.joblib does not exist (or fails to load), everything here quietly does nothing
and the app behaves exactly as before.
"""
import io
import os

from PIL import Image, ImageOps

HEAD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_detector_head.joblib")
HEAD_NAME = "nErv trained head (CLIP + classifier)"

# False = the third opinion is SHOWN but does not change the verdict.
# Set it to True once the results of build_detector.py show it is at least as good as the other two.
COUNT_IN_VERDICT = True

_state = {"clf": None, "model": None, "processor": None}


def _load():
    if not os.path.exists(HEAD_FILE):
        print(f"[trained_head] {os.path.basename(HEAD_FILE)} not found - third opinion disabled.")
        return
    try:
        import joblib
        from transformers import CLIPImageProcessor, CLIPModel

        saved = joblib.load(HEAD_FILE)
        clip_name = saved.get("clip_model", "openai/clip-vit-base-patch32")
        _state["clf"] = saved["classifier"]
        _state["model"] = CLIPModel.from_pretrained(clip_name).eval()
        _state["processor"] = CLIPImageProcessor.from_pretrained(clip_name)
        print("[trained_head] trained classifier loaded - third opinion enabled.")
    except Exception as e:
        _state["clf"] = None
        print(f"[trained_head] could not load the trained classifier ({e}) - third opinion disabled.")


_load()


def _prepare(image):
    """Same preprocessing as training (train_detector.load_clean): upright, RGB, <=1024 px, JPEG q90."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    img.thumbnail((1024, 1024), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _embed(image):
    """CLIP image features, length 1. Same steps as embed_images() in build_detector.py."""
    import torch

    inputs = _state["processor"](images=[_prepare(image)], return_tensors="pt")
    with torch.no_grad():
        out = _state["model"].get_image_features(**inputs)
    out = getattr(out, "pooler_output", out)
    out = out / out.norm(dim=-1, keepdim=True)
    return out.cpu().numpy().astype("float32")


def head_score(image):
    """Chance (0-1) that the image is AI-generated, or None if the trained head is not available."""
    if _state["clf"] is None:
        return None
    return float(_state["clf"].predict_proba(_embed(image))[0, 1])


def add_trained_head(result, image):
    """Add the third opinion to the dict produced by main.detect_ai_generated()."""
    try:
        p = head_score(image)
    except Exception as e:
        print(f"[trained_head] scoring failed, skipping the third opinion: {e}")
        p = None
    if p is None:
        return result

    result["model_3"] = {
        "name": HEAD_NAME,
        "artificial_score": round(p, 4),
        "real_score": round(1 - p, 4),
        "counted": COUNT_IN_VERDICT,
    }
    if COUNT_IN_VERDICT:
        scores = [result["model_1"]["artificial_score"], result["model_2"]["artificial_score"], p]
        avg = sum(scores) / len(scores)
        result["average_artificial_score"] = round(avg, 4)
        result["models_agree"] = len({s > 0.5 for s in scores}) == 1
        result["verdict"] = "Likely AI-generated" if avg > 0.5 else "Likely authentic / human-made"
    return result