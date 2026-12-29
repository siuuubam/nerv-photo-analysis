from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS
import io
import base64
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
from transformers import pipeline

app = FastAPI()

# ---------- AI-generated image detection models ----------
# Loaded ONCE at startup (not per-request) -- this is why server start/reload
# takes longer now. Two different architectures used for cross-verification.

print("Loading AI-detection models (first run downloads them, may take a while)...")
ai_detector_1 = pipeline("image-classification", model="Organika/sdxl-detector")
ai_detector_2 = pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector")
print("AI-detection models loaded.")


def normalize_ai_label(label):
    label_lower = label.lower()
    if any(k in label_lower for k in ["artificial", "fake", "ai", "generated", "synthetic", "deepfake"]):
        return "artificial"
    if any(k in label_lower for k in ["human", "real", "authentic", "natural", "genuine"]):
        return "real"
    return "unknown"


def run_ai_detector(pipe, image):
    results = pipe(image)
    scores = {"artificial": 0.0, "real": 0.0, "unknown": 0.0}
    for r in results:
        norm = normalize_ai_label(r["label"])
        scores[norm] += r["score"]
    return {
        "artificial_score": round(float(scores["artificial"]), 4),
        "real_score": round(float(scores["real"]), 4),
        "raw_labels": [{"label": r["label"], "score": round(float(r["score"]), 4)} for r in results],
    }


def detect_ai_generated(image):
    image_rgb = image.convert("RGB")
    r1 = run_ai_detector(ai_detector_1, image_rgb)
    r2 = run_ai_detector(ai_detector_2, image_rgb)

    avg_artificial = (r1["artificial_score"] + r2["artificial_score"]) / 2
    models_agree = (r1["artificial_score"] > 0.5) == (r2["artificial_score"] > 0.5)
    verdict = "Likely AI-generated" if avg_artificial > 0.5 else "Likely authentic / human-made"

    return {
        "model_1": {"name": "Organika/sdxl-detector (ViT)", **r1},
        "model_2": {"name": "Ateeqq/ai-vs-human-image-detector (SigLIP)", **r2},
        "average_artificial_score": round(avg_artificial, 4),
        "models_agree": models_agree,
        "verdict": verdict,
    }


def interpret_ai_detection(result):
    agree_text = "Both models agree" if result["models_agree"] else "The two models DISAGREE"
    return (
        result["verdict"],
        f"{agree_text} on this classification. Average AI-likelihood score: {result['average_artificial_score']}. "
        "This uses two independently-trained open-source models with different architectures (ViT and SigLIP) "
        "as a cross-check -- agreement between them is a stronger signal than either alone, but neither model "
        "is perfect. Both can misclassify unusual, highly stylized, high-contrast, or heavily-edited real photos "
        "-- a documented limitation of open-source detectors. Treat this as one signal among several, not a "
        "final verdict."
    )


# ---------- EXIF ----------

def get_exif_tags(image):
    exif_data = image.getexif()
    tags = []
    for tag_id, value in exif_data.items():
        tag_name = TAGS.get(tag_id, str(tag_id))
        if isinstance(value, bytes):
            try:
                value = value.decode(errors="replace")
            except Exception:
                value = str(value)
        value_str = str(value)
        if len(value_str) > 80:
            value_str = value_str[:80] + "…"
        tags.append({"tag": tag_name, "value": value_str})
    return tags


# ---------- Histogram (brightness, single image, no reference) ----------

def analyze_histogram(image):
    gray = image.convert("L")
    histogram = gray.histogram()
    total_pixels = sum(histogram)

    black_clipped_pct = (histogram[0] / total_pixels) * 100
    white_clipped_pct = (histogram[255] / total_pixels) * 100
    average_bin = total_pixels / 256
    max_bin = max(histogram)
    spike_ratio = max_bin / average_bin if average_bin > 0 else 0

    flags = []
    if black_clipped_pct > 5:
        flags.append(f"{black_clipped_pct:.1f}% of pixels are pure black (fully crushed shadows).")
    if white_clipped_pct > 5:
        flags.append(f"{white_clipped_pct:.1f}% of pixels are pure white (fully blown highlights).")
    if spike_ratio > 15:
        flags.append("The brightness distribution has an unusually sharp spike at one level.")

    return {
        "black_clipped_pct": round(black_clipped_pct, 2),
        "white_clipped_pct": round(white_clipped_pct, 2),
        "spike_ratio": round(spike_ratio, 2),
        "flags": flags,
        "note": (
            "This check only looks for anomalies WITHIN this single photo. It cannot detect "
            "'this is brighter than before' -- use Compare mode for relative change."
        ),
    }


# ---------- Resampling / interpolation-artifact detection (no reference needed) ----------

def pil_to_cv2(image):
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_base64(cv_img):
    success, buffer = cv2.imencode(".png", cv_img)
    return base64.b64encode(buffer).decode("utf-8")


def compute_resampling_map(gray_float, block_size=48, stride=24):
    h, w = gray_float.shape
    laplacian = cv2.Laplacian(gray_float, cv2.CV_64F, ksize=3)

    scores = []
    directions = []
    for y in range(0, max(h - block_size, 1), stride):
        score_row = []
        dir_row = []
        for x in range(0, max(w - block_size, 1), stride):
            block = laplacian[y:y + block_size, x:x + block_size]
            if block.shape[0] < block_size or block.shape[1] < block_size:
                score_row.append(0.0)
                dir_row.append("none")
                continue

            f = np.fft.fft2(block)
            fshift = np.fft.fftshift(f)
            magnitude = np.abs(fshift)

            cy, cx = block_size // 2, block_size // 2
            r = 4
            magnitude[cy - r:cy + r, cx - r:cx + r] = 0

            nonzero = magnitude[magnitude > 0]
            if nonzero.size == 0:
                score_row.append(0.0)
                dir_row.append("none")
                continue

            median_val = float(np.median(nonzero))
            peak_idx = np.unravel_index(np.argmax(magnitude), magnitude.shape)
            peak_val = float(magnitude[peak_idx])
            peak_ratio = peak_val / median_val if median_val > 0 else 0.0
            score_row.append(peak_ratio)

            dy = abs(peak_idx[0] - cy)
            dx = abs(peak_idx[1] - cx)
            if peak_ratio < 4:
                dir_row.append("none")
            elif dy > dx * 1.3:
                dir_row.append("vertical")
            elif dx > dy * 1.3:
                dir_row.append("horizontal")
            else:
                dir_row.append("diagonal")

        scores.append(score_row)
        directions.append(dir_row)
    return scores, directions


def analyze_resampling(image):
    max_dim = 900
    w0, h0 = image.size
    working_image = image
    if max(w0, h0) > max_dim:
        scale = max_dim / max(w0, h0)
        working_image = image.resize((int(w0 * scale), int(h0 * scale)), Image.LANCZOS)

    gray = np.array(working_image.convert("L")).astype(np.float64)
    grid, directions = compute_resampling_map(gray, block_size=48, stride=24)

    flat_scores = [v for row in grid for v in row]
    flat_dirs = [d for row in directions for d in row]
    overall_score = float(np.percentile(flat_scores, 90)) if flat_scores else 0.0

    threshold = 6.0
    flagged_blocks = sum(1 for v in flat_scores if v > threshold)
    total_blocks = len(flat_scores)
    flagged_pct = round((flagged_blocks / total_blocks) * 100, 1) if total_blocks > 0 else 0.0
    flagged = overall_score > threshold

    dir_counts = {"horizontal": 0, "vertical": 0, "diagonal": 0, "none": 0}
    for v, d in zip(flat_scores, flat_dirs):
        if v > threshold:
            dir_counts[d] += 1
    dominant_direction = max(dir_counts, key=dir_counts.get) if flagged_blocks > 0 else "none"

    grid_arr = np.array(grid, dtype=np.float64)
    norm = cv2.normalize(grid_arr, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    colored_small = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    colored_full = cv2.resize(colored_small, (working_image.width, working_image.height), interpolation=cv2.INTER_CUBIC)

    base_cv = pil_to_cv2(working_image)
    overlay = cv2.addWeighted(base_cv, 0.55, colored_full, 0.45, 0)
    overlay_b64 = cv2_to_base64(overlay)

    return {
        "overall_score": round(overall_score, 2),
        "flagged": flagged,
        "threshold": threshold,
        "flagged_blocks": flagged_blocks,
        "total_blocks": total_blocks,
        "flagged_pct": flagged_pct,
        "dominant_direction": dominant_direction,
        "overlay_b64": overlay_b64,
    }


def interpret_resampling(result):
    direction_text = {
        "horizontal": "primarily HORIZONTAL periodicity -- more commonly seen with WIDTH-WISE stretching",
        "vertical": "primarily VERTICAL periodicity -- more commonly seen with HEIGHT-WISE stretching",
        "diagonal": "a mixed/diagonal periodicity pattern",
        "none": "no clear directional pattern",
    }.get(result["dominant_direction"], "no clear directional pattern")

    if result["flagged"]:
        return (
            "Possible resampling artifacts detected",
            f"{result['flagged_blocks']} of {result['total_blocks']} regions ({result['flagged_pct']}%) show "
            f"frequency patterns consistent with interpolation. Flagged regions mostly show {direction_text}. "
            "Heuristic signal only -- not scientifically calibrated proof."
        )
    return (
        "No significant resampling artifacts detected",
        f"{result['flagged_blocks']} of {result['total_blocks']} regions flagged ({result['flagged_pct']}%)."
    )


# ---------- Two-photo comparison helpers ----------

def fit_to_aspect(image, target_aspect):
    w, h = image.size
    current_aspect = w / h
    if current_aspect > target_aspect:
        new_w = int(h * target_aspect)
        left = (w - new_w) // 2
        image = image.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / target_aspect)
        top = (h - new_h) // 2
        image = image.crop((0, top, w, top + new_h))
    return image


def pil_to_base64(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def compute_composition_change(cv_a, cv_b):
    hsv_a = cv2.cvtColor(cv_a, cv2.COLOR_BGR2HSV).astype(float)
    hsv_b = cv2.cvtColor(cv_b, cv2.COLOR_BGR2HSV).astype(float)
    gray_a = cv2.cvtColor(cv_a, cv2.COLOR_BGR2GRAY).astype(float)
    gray_b = cv2.cvtColor(cv_b, cv2.COLOR_BGR2GRAY).astype(float)

    brightness_a, brightness_b = float(gray_a.mean()), float(gray_b.mean())
    contrast_a, contrast_b = float(gray_a.std()), float(gray_b.std())
    sat_a, sat_b = float(hsv_a[..., 1].mean()), float(hsv_b[..., 1].mean())

    brightness_pct = ((brightness_b - brightness_a) / brightness_a) * 100 if brightness_a > 0 else 0
    contrast_pct = ((contrast_b - contrast_a) / contrast_a) * 100 if contrast_a > 0 else 0
    saturation_pct = ((sat_b - sat_a) / sat_a) * 100 if sat_a > 0 else 0

    composition_change_pct = (abs(brightness_pct) + abs(contrast_pct) + abs(saturation_pct)) / 3

    return {
        "brightness_a": round(brightness_a, 1), "brightness_b": round(brightness_b, 1), "brightness_pct": round(brightness_pct, 1),
        "contrast_a": round(contrast_a, 1), "contrast_b": round(contrast_b, 1), "contrast_pct": round(contrast_pct, 1),
        "saturation_a": round(sat_a, 1), "saturation_b": round(sat_b, 1), "saturation_pct": round(saturation_pct, 1),
        "composition_change_pct": round(composition_change_pct, 1),
    }


def compute_transformation_change(gray_a, gray_b, avg_displacement_px, diagonal_px):
    orb = cv2.ORB_create(2000)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    result = {
        "affine_found": False,
        "scale_x": None,
        "scale_y": None,
        "rotation_deg": None,
        "global_stretch_pct": 0.0,
        "local_displacement_pct": round((avg_displacement_px / diagonal_px) * 100, 2) if diagonal_px > 0 else 0.0,
    }

    if des_a is not None and des_b is not None and len(des_a) >= 4 and len(des_b) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des_a, des_b), key=lambda m: m.distance)[:200]
        if len(matches) >= 8:
            pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches])
            pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches])
            affine, inliers = cv2.estimateAffinePartial2D(pts_a, pts_b, method=cv2.RANSAC)
            if affine is not None:
                scale_x = float(np.sqrt(affine[0, 0] ** 2 + affine[1, 0] ** 2))
                scale_y = float(np.sqrt(affine[0, 1] ** 2 + affine[1, 1] ** 2))
                rotation_deg = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
                result.update({
                    "affine_found": True,
                    "scale_x": round(scale_x, 4),
                    "scale_y": round(scale_y, 4),
                    "rotation_deg": round(rotation_deg, 2),
                    "global_stretch_pct": round((abs(scale_x - 1) + abs(scale_y - 1)) / 2 * 100, 2),
                })

    result["transformation_change_pct"] = round(
        (result["global_stretch_pct"] + result["local_displacement_pct"]) / 2, 2
    )
    return result


def compute_regional_uniformity(diff_gray, grid=6):
    h, w = diff_gray.shape
    cell_h, cell_w = h // grid, w // grid
    means = []
    for i in range(grid):
        row = []
        for j in range(grid):
            cell = diff_gray[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            row.append(float(np.mean(cell)) if cell.size > 0 else 0.0)
        means.append(row)
    flat = [v for row in means for v in row]
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    uniformity = 1 - (std_val / mean_val) if mean_val > 0 else 1.0
    uniformity = max(0.0, min(1.0, uniformity))
    return means, round(mean_val, 2), round(std_val, 2), round(uniformity, 3)


def compare_images(image_a, image_b):
    image_a = ImageOps.exif_transpose(image_a.convert("RGB"))
    image_b = ImageOps.exif_transpose(image_b.convert("RGB"))

    target_aspect = image_a.width / image_a.height
    image_b_fitted = fit_to_aspect(image_b, target_aspect)

    target_size = (
        min(image_a.width, image_b_fitted.width),
        min(image_a.height, image_b_fitted.height),
    )
    a_resized = image_a.resize(target_size, Image.LANCZOS)
    b_resized = image_b_fitted.resize(target_size, Image.LANCZOS)

    cv_a = pil_to_cv2(a_resized)
    cv_b = pil_to_cv2(b_resized)
    gray_a = cv2.cvtColor(cv_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(cv_b, cv2.COLOR_BGR2GRAY)

    score, diff = ssim(gray_a, gray_b, full=True)
    diff_uint8 = (diff * 255).astype("uint8")
    diff_inverted = 255 - diff_uint8
    diff_heatmap = cv2.applyColorMap(diff_inverted, cv2.COLORMAP_JET)
    diff_b64 = cv2_to_base64(diff_heatmap)

    grid_means, region_mean, region_std, uniformity = compute_regional_uniformity(diff_inverted, grid=6)

    flow = cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    avg_displacement = float(np.mean(magnitude))
    max_displacement = float(np.max(magnitude))

    mag_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    flow_heatmap = cv2.applyColorMap(mag_normalized, cv2.COLORMAP_JET)
    flow_b64 = cv2_to_base64(flow_heatmap)

    composition = compute_composition_change(cv_a, cv_b)
    diagonal_px = float(np.sqrt(target_size[0] ** 2 + target_size[1] ** 2))
    transformation = compute_transformation_change(gray_a, gray_b, avg_displacement, diagonal_px)

    return {
        "ssim_score": round(float(score), 4),
        "diff_image_b64": diff_b64,
        "avg_displacement_px": round(avg_displacement, 3),
        "max_displacement_px": round(max_displacement, 3),
        "flow_image_b64": flow_b64,
        "compared_size": target_size,
        "region_mean": region_mean,
        "region_std": region_std,
        "uniformity": uniformity,
        "grid_means": grid_means,
        "composition": composition,
        "transformation": transformation,
    }


# ---------- ROUTES ----------

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html><head><title>nErv Photo Analysis</title></head>
    <body style="font-family: sans-serif; max-width: 600px; margin: 3rem auto;">
        <h1>📷 nErv Photo Analysis Service</h1>
        <p>Backend service. Real interface lives in the nErv app at /analyze.</p>
    </body></html>
    """


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    basic_info = {"filename": file.filename, "format": image.format, "size": image.size, "mode": image.mode}

    exif_data = image.getexif()
    exif_tags = get_exif_tags(image)
    exif_report = {
        "has_exif": len(exif_data) > 0,
        "exif_tag_count": len(exif_data),
        "tags": exif_tags,
    }

    hist_result = analyze_histogram(image)
    resampling_result = analyze_resampling(image)

    ai_result = detect_ai_generated(image)
    ai_headline, ai_explanation = interpret_ai_detection(ai_result)
    ai_result["headline"] = ai_headline
    ai_result["explanation"] = ai_explanation

    return {
        "basic_info": basic_info,
        "exif": exif_report,
        "histogram": hist_result,
        "resampling": resampling_result,
        "ai_detection": ai_result,
    }


@app.post("/compare-data")
async def compare_data(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    contents_a = await file_a.read()
    contents_b = await file_b.read()
    image_a = Image.open(io.BytesIO(contents_a))
    image_b = Image.open(io.BytesIO(contents_b))

    result = compare_images(image_a, image_b)
    return result