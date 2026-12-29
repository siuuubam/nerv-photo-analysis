"""
test_own_photos.py

Scores YOUR photos with the new trained classifier (ai_detector_head.joblib) and with the
two detectors already used in nErv, so you can see how each one does on photos like the
ones real users upload.

Folders to create and fill:
  mytest\\real   genuine camera photos (phone photos, WhatsApp-compressed, Picsart-edited, foggy...)
  mytest\\ai     AI images from tools the training data did NOT include (ChatGPT, Gemini, Midjourney...)

Run from the photo-analysis folder:   python test_own_photos.py
"""
import os
import sys

import joblib
import numpy as np
from transformers import CLIPImageProcessor, CLIPModel, pipeline

from train_detector import CLIP_NAME, artificial_score, embed, list_images, load_clean

TEST_DIR = "mytest"
HEAD_FILE = "ai_detector_head.joblib"


def pct(x):
    return f"{x * 100:5.1f}%"


def summarize(name, y_true, scores):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= 0.5).astype(int)
    parts = [f"{name:<34} accuracy {(y_pred == y_true).mean():>6.1%}"]
    if (y_true == 1).any():
        caught = int((y_pred[y_true == 1] == 1).sum())
        total = int((y_true == 1).sum())
        parts.append(f"AI caught {caught}/{total}")
    if (y_true == 0).any():
        flagged = int((y_pred[y_true == 0] == 1).sum())
        total = int((y_true == 0).sum())
        parts.append(f"real wrongly flagged {flagged}/{total}")
    print("   ".join(parts))


def main():
    if not os.path.exists(HEAD_FILE):
        print(f"{HEAD_FILE} not found. Run  python train_detector.py  first.")
        sys.exit(1)

    real_paths = list_images(os.path.join(TEST_DIR, "real"))
    ai_paths = list_images(os.path.join(TEST_DIR, "ai"))
    print(f"Found {len(real_paths)} real photos and {len(ai_paths)} AI images in '{TEST_DIR}'.")
    if not real_paths and not ai_paths:
        print("Nothing to test. Put photos in mytest\\real and mytest\\ai and run again.")
        sys.exit(1)

    paths = real_paths + ai_paths
    truth = np.array([0] * len(real_paths) + [1] * len(ai_paths))  # 0 = real, 1 = AI

    saved = joblib.load(HEAD_FILE)
    clf = saved["classifier"]
    clip_name = saved.get("clip_model", CLIP_NAME)

    print("\nLoading CLIP and the two existing detectors...")
    clip_model = CLIPModel.from_pretrained(clip_name).eval()
    clip_processor = CLIPImageProcessor.from_pretrained(clip_name)
    det1 = pipeline("image-classification", model="Organika/sdxl-detector")
    det2 = pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector")

    print("\nScoring your images...")
    new_scores = clf.predict_proba(embed(paths, clip_model, clip_processor))[:, 1]
    s1, s2 = [], []
    for p in paths:
        img = load_clean(p)
        s1.append(artificial_score(det1, img))
        s2.append(artificial_score(det2, img))
    s1, s2 = np.array(s1), np.array(s2)
    avg = (s1 + s2) / 2

    print("\nChance each detector gives that the image is AI (50% or more counts as 'AI'):")
    print(f"{'file':<38}{'truth':<7}{'NEW':>8}{'model 1':>9}{'model 2':>9}{'avg 1+2':>9}")
    for p, t, n, a, b, c in zip(paths, truth, new_scores, s1, s2, avg):
        name = os.path.basename(p)
        if len(name) > 36:
            name = name[:16] + "~" + name[-19:]  # keep the start AND the end so similar names stay distinguishable
        wrong = (n >= 0.5) != bool(t)
        line = f"{name:<38}{'AI' if t else 'real':<7}{pct(n):>8}{pct(a):>9}{pct(b):>9}{pct(c):>9}"
        print(line + ("   <-- NEW is wrong" if wrong else ""))

    print("\n=== SUMMARY ===")
    summarize("Model 1 (Organika ViT)", truth, s1)
    summarize("Model 2 (Ateeqq SigLIP)", truth, s2)
    summarize("Both existing models averaged", truth, avg)
    summarize("NEW: CLIP + trained classifier", truth, new_scores)


if __name__ == "__main__":
    main()