"""
train_detector.py
Trains a small AI-vs-real classifier on top of frozen CLIP image features,
then compares it with the two detectors already used in nErv, on the same
held-out photos.

Run from the photo-analysis folder:  python train_detector.py
"""
import glob
import io
import os
import sys

# Be patient with slow connections (these must be set BEFORE transformers is imported)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import CLIPImageProcessor, CLIPModel, pipeline

DATASET_DIR = "dataset"
CLIP_NAME = "openai/clip-vit-base-patch32"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
MIN_PER_CLASS = 20


def list_images(folder):
    paths = glob.glob(os.path.join(folder, "*"))
    return sorted(p for p in paths if p.lower().endswith(EXTENSIONS))


def load_clean(path):
    """
    Open an image and re-save it as a JPEG at fixed quality. Without this, the
    model can cheat by learning file format (e.g. PNG = AI, JPEG = real)
    instead of learning anything about the picture itself.
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1024, 1024), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def embed(paths, model, processor, batch_size=16):
    """Turn each image into a vector of numbers (its CLIP 'embedding')."""
    chunks = []
    for i in range(0, len(paths), batch_size):
        batch = [load_clean(p) for p in paths[i:i + batch_size]]
        inputs = processor(images=batch, return_tensors="pt")
        with torch.no_grad():
            out = model.get_image_features(**inputs)
        out = getattr(out, "pooler_output", out)  # handles library version differences
        out = out / out.norm(dim=-1, keepdim=True)
        chunks.append(out.cpu().numpy())
        print(f"  embedded {min(i + batch_size, len(paths))}/{len(paths)}")
    return np.vstack(chunks)


def normalize_label(label):
    l = label.lower()
    if any(k in l for k in ["artificial", "fake", "ai", "generated", "synthetic", "deepfake"]):
        return "artificial"
    if any(k in l for k in ["human", "real", "authentic", "natural", "genuine"]):
        return "real"
    return "unknown"


def artificial_score(pipe, img):
    return sum(r["score"] for r in pipe(img) if normalize_label(r["label"]) == "artificial")


def show_labels(name, pipe):
    labels = pipe.model.config.id2label
    print(f"{name} labels: {labels}")
    for label in labels.values():
        if normalize_label(label) == "unknown":
            print(f"  WARNING: label '{label}' was not recognised, so scores for {name} may be wrong")


def report(name, y_true, scores):
    y_pred = (np.asarray(scores) >= 0.5).astype(int)
    y_true = np.asarray(y_true)
    accuracy = (y_pred == y_true).mean()
    ai_caught = (y_pred[y_true == 1] == 1).mean() if (y_true == 1).any() else 0.0
    false_alarms = (y_pred[y_true == 0] == 1).mean() if (y_true == 0).any() else 0.0
    print(f"{name:<34} {accuracy:>7.1%} {ai_caught:>12.1%} {false_alarms:>14.1%}")


def main():
    real_paths = list_images(os.path.join(DATASET_DIR, "real"))
    ai_paths = list_images(os.path.join(DATASET_DIR, "ai"))
    print(f"Found {len(real_paths)} real photos and {len(ai_paths)} AI images.")

    smallest = min(len(real_paths), len(ai_paths))
    if smallest < MIN_PER_CLASS:
        print(f"Need at least {MIN_PER_CLASS} images in each folder (aim for 150+). Add more and run again.")
        sys.exit(1)
    if smallest < 100:
        print("WARNING: fewer than 100 per class, so the numbers below will be unreliable.")

    paths = real_paths + ai_paths
    labels = np.array([0] * len(real_paths) + [1] * len(ai_paths))  # 0 = real, 1 = AI

    train_paths, test_paths, y_train, y_test = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"Training on {len(train_paths)} images, testing on {len(test_paths)} held-out images.")

    print("\nLoading CLIP (about 600 MB the first time, needs internet; finished files are kept if it stops)...")
    clip_model = CLIPModel.from_pretrained(CLIP_NAME).eval()
    clip_processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)  # images only, no tokenizer needed

    print("Embedding training images...")
    x_train = embed(train_paths, clip_model, clip_processor)
    print("Embedding test images...")
    x_test = embed(test_paths, clip_model, clip_processor)

    print("\nTraining classifier...")
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(x_train, y_train)
    clip_scores = clf.predict_proba(x_test)[:, 1]

    print("\nLoading the two existing detectors for comparison...")
    det1 = pipeline("image-classification", model="Organika/sdxl-detector")
    det2 = pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector")
    show_labels("Model 1 (Organika ViT)", det1)
    show_labels("Model 2 (Ateeqq SigLIP)", det2)

    s1, s2 = [], []
    for i, p in enumerate(test_paths):
        img = load_clean(p)
        s1.append(artificial_score(det1, img))
        s2.append(artificial_score(det2, img))
        print(f"  scored {i + 1}/{len(test_paths)}")
    s1, s2 = np.array(s1), np.array(s2)

    print(f"\n=== RESULTS on {len(test_paths)} held-out images ===")
    print(f"{'Detector':<34} {'accuracy':>8} {'AI caught':>12} {'real wrongly flagged':>22}")
    report("Model 1 (Organika ViT)", y_test, s1)
    report("Model 2 (Ateeqq SigLIP)", y_test, s2)
    report("Both existing models averaged", y_test, (s1 + s2) / 2)
    report("NEW: CLIP + trained classifier", y_test, clip_scores)

    wrong = [os.path.basename(p) for p, y, s in zip(test_paths, y_test, clip_scores) if (s >= 0.5) != bool(y)]
    print(f"\nImages the NEW model got wrong ({len(wrong)}):")
    for name in wrong:
        print("  ", name)

    joblib.dump({"classifier": clf, "clip_model": CLIP_NAME}, "ai_detector_head.joblib")
    print("\nSaved the trained classifier to ai_detector_head.joblib")


if __name__ == "__main__":
    main()