"""
build_detector.py   --   run ONCE.

What it does, start to finish:
  1. Streams two big public datasets over the internet (no image files are saved to your disk).
  2. Turns every image into a short list of numbers (CLIP features) on the fly.
  3. Trains the AI-vs-real classifier and tests it honestly:
        train on dataset A -> test on dataset B, and the other way round.
     Each dataset has different generators and different real photos, so this shows how the
     model copes with images it has never seen the like of.
  4. Compares it with your two existing detectors on 300 images from dataset B.
  5. Trains the FINAL classifier on everything and saves it as ai_detector_head.joblib.

If your internet drops, just run it again: finished parts are saved in the 'features' folder and
are skipped. Disk use is tiny (the 'features' folder is about 30 MB).

Run from the photo-analysis folder, in a normal (not offline) terminal:   python build_detector.py
"""
import glob
import io
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import warnings

import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)

from train_detector import CLIP_NAME, artificial_score, load_clean

# ---- Settings you may change --------------------------------------------------------------
PER_CLASS = 3000           # images per class, per dataset  (3000 x 2 classes x 2 datasets = 12,000)
BASELINE_PER_CLASS = 150   # images from dataset B that the two existing detectors also score
PREVIEWS_PER_CLASS = 12    # tiny thumbnails saved so you can eyeball what the data looks like
# --------------------------------------------------------------------------------------------

REPO_A = "Shanmuk4622/ai-detection-dataset-v2"
REPO_B = "julienlucas/midjourney-dalle-sd-nanobananapro-dataset"
GENERATORS_A = ["sd15", "sdxl", "flux_schnell", "kandinsky22", "pixart_sigma", "wuerstchen"]
SKIP_FILES = {"manifest.parquet", "splits.parquet"}
FEATURE_DIR = "features"
PREVIEW_DIR = "preview"
HEAD_FILE = "ai_detector_head.joblib"
BATCH = 32
SEED = 42

_fs = None


# ------------------------------------------------------------------ reading the datasets
def list_parquet(repo):
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".parquet") and os.path.basename(f) not in SKIP_FILES)


def open_shard(repo, path):
    global _fs
    from huggingface_hub import HfFileSystem

    if _fs is None:
        _fs = HfFileSystem()
    return _fs.open(f"datasets/{repo}/{path}", "rb")


def label_names(pf):
    try:
        meta = pf.schema_arrow.metadata or {}
        info = json.loads(meta[b"huggingface"].decode("utf-8"))
        names = info["info"]["features"]["label"]["names"]
        if names:
            return list(names)
    except Exception:
        pass
    return ["fake", "real"]


def image_bytes(value):
    return value.get("bytes") if isinstance(value, dict) else value


class SourceA:
    """Shanmuk4622/ai-detection-dataset-v2: Flickr-style real photos + 6 open-source generators."""
    name, repo, columns, baseline = "A", REPO_A, ["image", "label", "generator"], False

    def caps(self):
        caps = {("real", "real"): PER_CLASS}
        for g in GENERATORS_A:
            caps[("ai", g)] = max(1, PER_CLASS // len(GENERATORS_A))
        return caps

    def shards(self):
        files = list_parquet(self.repo)
        real = [f for f in files if "real/" in f]
        ai = [f for f in files if "real/" not in f]
        rng = random.Random(SEED)
        rng.shuffle(real)
        rng.shuffle(ai)
        return real + ai

    def skip(self, shard, counts, caps):
        if "real/" in shard:
            return counts[("real", "real")] >= caps[("real", "real")]
        hint = next((g for g in GENERATORS_A if g in shard), None)
        return hint is not None and counts[("ai", hint)] >= caps[("ai", hint)]

    def classifier(self, pf, shard):
        in_real_folder = "real/" in shard

        def classify(row):
            lab = row.get("label")
            if lab == 0 or (lab is None and in_real_folder):
                return ("real", "real")
            if lab == 1 and row.get("generator") in GENERATORS_A:
                return ("ai", row["generator"])
            return None

        return classify


class SourceB:
    """julienlucas/midjourney-dalle-sd-nanobananapro-dataset: Midjourney, DALL-E, SD, Nano Banana Pro."""
    name, repo, columns, baseline = "B", REPO_B, ["image", "label"], True

    def caps(self):
        return {("real", "real"): PER_CLASS, ("ai", "ai"): PER_CLASS}

    def shards(self):
        files = list_parquet(self.repo)
        random.Random(SEED).shuffle(files)
        return files

    def skip(self, shard, counts, caps):
        return False

    def classifier(self, pf, shard):
        names = label_names(pf)

        def classify(row):
            lab = row.get("label")
            if lab is None or not (0 <= lab < len(names)):
                return None
            n = str(names[lab]).lower()
            if n == "real":
                return ("real", "real")
            if n == "fake":
                return ("ai", "ai")
            return None

        return classify


# ------------------------------------------------------------------ models
class Models:
    """Loads CLIP right away and the two existing detectors only if they are needed."""

    def __init__(self):
        from transformers import CLIPImageProcessor, CLIPModel

        print("Loading CLIP ...")
        self.clip_model = CLIPModel.from_pretrained(CLIP_NAME).eval()
        self.clip_processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)
        self._dets = None

    def detectors(self):
        if self._dets is None:
            from transformers import pipeline

            print("Loading the two existing detectors (for the comparison) ...")
            self._dets = (
                pipeline("image-classification", model="Organika/sdxl-detector"),
                pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector"),
            )
        return self._dets


def embed_images(images, clip_model, clip_processor):
    """Must stay identical to embed() in train_detector.py: CLIP image features, length 1."""
    import torch

    inputs = clip_processor(images=images, return_tensors="pt")
    with torch.no_grad():
        out = clip_model.get_image_features(**inputs)
    out = getattr(out, "pooler_output", out)
    out = out / out.norm(dim=-1, keepdim=True)
    return out.cpu().numpy().astype("float32")


# ------------------------------------------------------------------ collecting features
def save_preview(img, source, cls, previews):
    key = (source, cls)
    if previews.get(key, 0) >= PREVIEWS_PER_CLASS:
        return
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    thumb = img.copy()
    thumb.thumbnail((256, 256))
    thumb.save(os.path.join(PREVIEW_DIR, f"{source}_{cls}_{previews.get(key, 0):02d}.jpg"), quality=85)
    previews[key] = previews.get(key, 0) + 1


def flush(pending, source, counts, models, base_counts, previews, out):
    imgs, keys = [], []
    for data, key in pending:
        try:
            imgs.append(load_clean(io.BytesIO(data)))
            keys.append(key)
        except Exception:
            counts[key] -= 1          # unreadable image: give the slot back
    if not imgs:
        return
    feats = embed_images(imgs, models.clip_model, models.clip_processor)
    for img, key, x in zip(imgs, keys, feats):
        s1 = s2 = np.nan
        if source.baseline and base_counts[key[0]] < BASELINE_PER_CLASS:
            det1, det2 = models.detectors()
            s1, s2 = artificial_score(det1, img), artificial_score(det2, img)
            base_counts[key[0]] += 1
        out["X"].append(x)
        out["cls"].append(key[0])
        out["grp"].append(key[1])
        out["s1"].append(s1)
        out["s2"].append(s2)
        save_preview(img, source.name, key[0], previews)


def process_shard(source, shard, counts, caps, models, base_counts, previews):
    import pyarrow.parquet as pq

    out = {"X": [], "cls": [], "grp": [], "s1": [], "s2": []}
    with open_shard(source.repo, shard) as f:
        pf = pq.ParquetFile(f)
        classify = source.classifier(pf, shard)
        cols = [c for c in source.columns if c in set(pf.schema_arrow.names)]
        pending = []
        for batch in pf.iter_batches(batch_size=BATCH, columns=cols):
            for row in batch.to_pylist():
                key = classify(row)
                if key is None or key not in caps or counts[key] >= caps[key]:
                    continue
                data = image_bytes(row.get("image"))
                if not data:
                    continue
                counts[key] += 1
                pending.append((data, key))
            if len(pending) >= BATCH:
                flush(pending, source, counts, models, base_counts, previews, out)
                pending = []
            if all(counts[k] >= caps[k] for k in caps):
                break
        flush(pending, source, counts, models, base_counts, previews, out)
    return out


def save_checkpoint(path, out):
    X = np.array(out["X"], dtype="float32") if out["X"] else np.zeros((0, 0), dtype="float32")
    np.savez_compressed(
        path, X=X,
        cls=np.array(out["cls"], dtype="U8"), grp=np.array(out["grp"], dtype="U16"),
        s1=np.array(out["s1"], dtype="float32"), s2=np.array(out["s2"], dtype="float32"),
    )


def collect(source, models):
    folder = os.path.join(FEATURE_DIR, source.name)
    os.makedirs(folder, exist_ok=True)
    caps = source.caps()
    counts = {k: 0 for k in caps}
    base_counts = {"real": 0, "ai": 0}
    previews = {}
    if os.path.isdir(PREVIEW_DIR):
        for fn in os.listdir(PREVIEW_DIR):
            parts = fn.split("_")
            if len(parts) >= 3:
                previews[(parts[0], parts[1])] = previews.get((parts[0], parts[1]), 0) + 1

    try:
        shards = source.shards()
    except Exception as e:
        print(f"[{source.name}] Could not list the dataset files: {e}\nCheck your internet and run again.")
        return False
    if not shards:
        print(f"[{source.name}] No data files found in {source.repo}.")
        return False
    print(f"\n[{source.name}] {source.repo}: {len(shards)} data files; target {sum(caps.values())} images.")

    # Restore everything finished in earlier runs FIRST, so a retried file never over-collects.
    for idx in range(len(shards)):
        ckpt = os.path.join(folder, f"{idx:04d}.npz")
        if os.path.exists(ckpt):
            d = np.load(ckpt, allow_pickle=False)
            for c, g in zip(d["cls"], d["grp"]):
                counts[(str(c), str(g))] += 1
            for c, s in zip(d["cls"], d["s1"]):
                if not np.isnan(s):
                    base_counts[str(c)] += 1
    if sum(counts.values()):
        print(f"[{source.name}] already have {sum(counts.values())} images from an earlier run.")

    t0 = time.time()
    for idx, shard in enumerate(shards):
        ckpt = os.path.join(folder, f"{idx:04d}.npz")
        if os.path.exists(ckpt):
            continue
        if all(counts[k] >= caps[k] for k in caps):
            break
        if source.skip(shard, counts, caps):
            continue

        snapshot, base_snapshot = dict(counts), dict(base_counts)
        try:
            out = process_shard(source, shard, counts, caps, models, base_counts, previews)
        except Exception as e:
            counts.clear(); counts.update(snapshot)
            base_counts.clear(); base_counts.update(base_snapshot)
            print(f"  [{source.name}] problem with {shard}: {e}\n  Skipping it; run the script again to retry.")
            continue
        save_checkpoint(ckpt, out)
        got = sum(counts.values())
        print(f"  [{source.name}] file {idx + 1}/{len(shards)}: kept {len(out['X'])} images "
              f"-> {got}/{sum(caps.values())} total   ({(time.time() - t0) / 60:.1f} min)")

    got = sum(counts.values())
    print(f"[{source.name}] collected {got} of {sum(caps.values())} images.")
    return got > 0


def load_features(source_name):
    parts = [np.load(p, allow_pickle=False) for p in sorted(glob.glob(os.path.join(FEATURE_DIR, source_name, "*.npz")))]
    parts = [d for d in parts if d["X"].shape[0] > 0]
    if not parts:
        return None
    return {k: np.concatenate([d[k] for d in parts]) for k in ("X", "cls", "grp", "s1", "s2")}


# ------------------------------------------------------------------ training and testing
def fit(X, y):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    clf = Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1.0], cv=3, max_iter=3000,
                                    class_weight="balanced", scoring="accuracy")),
    ])
    clf.fit(X, y)
    return clf


def summary_row(name, y, p):
    y = np.asarray(y)
    pred = (np.asarray(p) >= 0.5).astype(int)
    acc = (pred == y).mean()
    caught, n_ai = int(((pred == 1) & (y == 1)).sum()), int((y == 1).sum())
    flagged, n_real = int(((pred == 1) & (y == 0)).sum()), int((y == 0).sum())
    return f"{name:<34} {acc:>7.1%}   AI caught {caught}/{n_ai}   real wrongly flagged {flagged}/{n_real}"


def check_dependencies():
    try:
        import pyarrow  # noqa: F401
        import huggingface_hub  # noqa: F401
        import joblib  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as e:
        print(f"Missing package: {e.name}. Run:  pip install pyarrow huggingface_hub scikit-learn joblib")
        sys.exit(1)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        print("HF_HUB_OFFLINE is set in this terminal, so nothing can be downloaded.")
        print("Open a NEW terminal tab (the setting only lives in the old one) and try again.")
        sys.exit(1)


def main(models=None):
    check_dependencies()
    import joblib

    started = time.time()
    models = models or Models()
    ok_a = collect(SourceA(), models)
    ok_b = collect(SourceB(), models)

    A, B = load_features("A"), load_features("B")
    if A is None or B is None:
        print("\nNot enough data was collected from one of the datasets. Run the script again "
              "(finished parts are kept) and send me the messages above if it keeps happening.")
        sys.exit(1)

    yA, yB = (A["cls"] == "ai").astype(int), (B["cls"] == "ai").astype(int)
    print(f"\nCollected  A: {int((yA == 0).sum())} real + {int((yA == 1).sum())} AI    "
          f"B: {int((yB == 0).sum())} real + {int((yB == 1).sum())} AI")
    if min((yA == 0).sum(), (yA == 1).sum(), (yB == 0).sum(), (yB == 1).sum()) < 20:
        print("A class has fewer than 20 images, so the results would be meaningless. Run again, or send me the log.")
        sys.exit(1)

    print("\n=== TEST 1: trained on A only, tested on B (never-seen generators and photos) ===")
    clf_a = fit(A["X"], yA)
    p_b = clf_a.predict_proba(B["X"])[:, 1]
    print(summary_row("NEW head (trained on A)", yB, p_b))

    print("\n=== TEST 2: trained on B only, tested on A ===")
    clf_b = fit(B["X"], yB)
    p_a = clf_b.predict_proba(A["X"])[:, 1]
    print(summary_row("NEW head (trained on B)", yA, p_a))
    print("   AI images caught, by generator in A:")
    for g in GENERATORS_A:
        m = A["grp"] == g
        if m.any():
            print(f"      {g:<14} {(p_a[m] >= 0.5).mean():>6.1%}  ({int(m.sum())} images)")

    sample = ~np.isnan(B["s1"])
    if sample.sum() >= 20:
        print(f"\n=== TEST 3: new head vs your two existing detectors, on the same {int(sample.sum())} B images ===")
        ys = yB[sample]
        s1, s2 = B["s1"][sample], B["s2"][sample]
        print(summary_row("Model 1 (Organika ViT)", ys, s1))
        print(summary_row("Model 2 (Ateeqq SigLIP)", ys, s2))
        print(summary_row("Both existing, averaged", ys, (s1 + s2) / 2))
        print(summary_row("NEW head (trained on A)", ys, p_b[sample]))

    print("\n=== FINAL: training on everything and saving ===")
    clf_all = fit(np.vstack([A["X"], B["X"]]), np.concatenate([yA, yB]))
    if os.path.exists(HEAD_FILE):
        os.replace(HEAD_FILE, "ai_detector_head.old.joblib")
        print("(your previous classifier was kept as ai_detector_head.old.joblib)")
    joblib.dump({"classifier": clf_all, "clip_model": CLIP_NAME}, HEAD_FILE)
    print(f"Saved {HEAD_FILE}   (total time {(time.time() - started) / 60:.1f} min)")
    print("The final model has seen all the data, so TEST 1 and TEST 2 above are the honest estimate of how it does.")
    print(f"Thumbnails to eyeball what the data looks like are in the '{PREVIEW_DIR}' folder.")


if __name__ == "__main__":
    main()