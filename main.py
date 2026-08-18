from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
import io
import base64
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

app = FastAPI()


# ---------- Shared styles ----------

PAGE_STYLE = """
<style>
    body { font-family: -apple-system, sans-serif; max-width: 700px; margin: 3rem auto; padding: 0 1rem; color: #222; }
    h1 { font-size: 1.6rem; }
    .card { background: white; border: 1px solid #eee; border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1.25rem; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }
    .card h2 { margin-top: 0; font-size: 1.05rem; }
    .badge { display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; color: white; }
    .muted { color: #666; font-size: 0.92rem; line-height: 1.5; }
    .stats { color: #999; font-size: 0.8rem; margin-top: 0.5rem; }
    details { margin-top: 0.75rem; }
    summary { cursor: pointer; font-size: 0.85rem; color: #0070f3; font-weight: 600; }
    .tech-box { background: #f7f7f8; border-radius: 6px; padding: 0.9rem 1rem; margin-top: 0.6rem; font-size: 0.82rem; color: #444; font-family: monospace; line-height: 1.6; }
    img.result-img { max-width: 100%; border-radius: 6px; margin-top: 0.5rem; }
    a.btn { display: inline-block; padding: 0.6rem 1.2rem; background: #0070f3; color: white; border-radius: 6px; font-weight: 600; text-decoration: none; }
    .metric-row { display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #f2f2f2; font-size: 0.9rem; }
    .metric-row:last-child { border-bottom: none; }
    .big-pct { font-size: 1.8rem; font-weight: 700; }
</style>
"""


# ---------- EXIF ----------

def interpret_exif(has_exif, tag_count):
    if not has_exif:
        return (
            "No camera metadata found",
            "This usually means the image is a screenshot, was downloaded from "
            "a messaging app or social media (which strip metadata automatically), "
            "or was exported from editing software. On its own, this does NOT prove "
            "the photo was manipulated — it just means we have no camera information to check."
        )
    elif tag_count < 8:
        return (
            f"Limited camera metadata found ({tag_count} fields)",
            "Some metadata survived, but it's a small amount. Treat this as a weak signal, "
            "not proof of anything by itself."
        )
    else:
        return (
            f"Rich camera metadata found ({tag_count} fields)",
            "This amount of metadata typically survives only on unedited photos "
            "straight from a camera or phone. Most editing tools strip some or all "
            "of this data when they re-save a file."
        )


# ---------- Histogram (single image) ----------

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
    }


def interpret_histogram(hist_result):
    flags = hist_result["flags"]
    if not flags:
        return (
            "Brightness distribution looks natural",
            "No unusual clipping or spiking detected. This is consistent with a photo "
            "that hasn't had heavy contrast/brightness editing — though subtle edits "
            "can still be invisible to this check."
        )
    explanation = " ".join(flags)
    return (
        f"{len(flags)} brightness pattern(s) flagged",
        explanation + " None of these alone prove editing occurred — but combined with "
        "other signals, they add supporting evidence."
    )


def render_histogram_svg(histogram):
    bucket_size = 4
    buckets = [sum(histogram[i:i + bucket_size]) for i in range(0, 256, bucket_size)]
    max_val = max(buckets) if max(buckets) > 0 else 1
    bar_width = 6
    chart_height = 140
    svg_width = len(buckets) * bar_width
    bars = ""
    for i, val in enumerate(buckets):
        bar_height = (val / max_val) * chart_height
        x = i * bar_width
        y = chart_height - bar_height
        bars += f'<rect x="{x}" y="{y}" width="{bar_width - 1}" height="{bar_height}" fill="#0070f3" />'
    return f"""
    <svg width="{svg_width}" height="{chart_height}" style="background:#fafafa; border-radius:6px;">{bars}</svg>
    <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#999; width:{svg_width}px;">
        <span>Black (0)</span><span>White (255)</span>
    </div>
    """


def render_generic_histogram_svg(data_flat, buckets=40, color="#f59e0b", height=110):
    data_flat = np.asarray(data_flat).flatten()
    counts, edges = np.histogram(data_flat, bins=buckets)
    max_count = counts.max() if counts.max() > 0 else 1
    bar_width = 8
    svg_width = buckets * bar_width
    bars = ""
    for i, c in enumerate(counts):
        bar_height = (c / max_count) * height
        x = i * bar_width
        y = height - bar_height
        bars += f'<rect x="{x}" y="{y}" width="{bar_width - 1}" height="{bar_height}" fill="{color}" />'
    return f'<svg width="{svg_width}" height="{height}" style="background:#fafafa; border-radius:6px;">{bars}</svg>'


# ---------- Image alignment helpers ----------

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


def pil_to_cv2(image):
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_base64(cv_img):
    success, buffer = cv2.imencode(".png", cv_img)
    return base64.b64encode(buffer).decode("utf-8")


def pil_to_base64(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------- Composition & Color analysis ----------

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


def interpret_composition(c):
    parts = []
    if abs(c["brightness_pct"]) > 5:
        d = "brighter" if c["brightness_pct"] > 0 else "darker"
        parts.append(f"the second image is {abs(c['brightness_pct'])}% {d}")
    if abs(c["contrast_pct"]) > 5:
        d = "higher" if c["contrast_pct"] > 0 else "lower"
        parts.append(f"contrast is {abs(c['contrast_pct'])}% {d}")
    if abs(c["saturation_pct"]) > 5:
        d = "more saturated" if c["saturation_pct"] > 0 else "less saturated"
        parts.append(f"colors are {abs(c['saturation_pct'])}% {d}")

    if not parts:
        return "No significant color/tone editing detected between the two versions."
    return "Compared to the original, " + ", ".join(parts) + "."


# ---------- Transformation & Geometry analysis ----------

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


def interpret_transformation(t):
    if not t["affine_found"]:
        return (
            "Could not reliably estimate global shape change",
            "Not enough matching visual features were found between the two images to measure "
            "stretching or scaling directly. This can happen with very plain/foggy/low-detail photos. "
            "The local pixel-movement data below is still meaningful."
        )
    sx, sy = t["scale_x"], t["scale_y"]
    parts = []
    if abs(sx - 1) > 0.02:
        d = "wider" if sx > 1 else "narrower"
        parts.append(f"content appears {abs(sx - 1) * 100:.1f}% {d} horizontally")
    if abs(sy - 1) > 0.02:
        d = "taller" if sy > 1 else "shorter"
        parts.append(f"{abs(sy - 1) * 100:.1f}% {d} vertically")
    if abs(t["rotation_deg"]) > 1:
        parts.append(f"rotated by roughly {abs(t['rotation_deg']):.1f}°")

    if not parts:
        return (
            "No significant global stretching, squeezing, or rotation detected",
            "The overall shape/proportions of the scene match closely between the two images."
        )
    return (
        "Geometric change detected",
        "Compared to the original, " + ", ".join(parts) + ". This measures overall/global shape "
        "change — for localized stretching in specific regions, see the pixel movement map below."
    )


# ---------- Uniformity grid ----------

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


def render_grid_svg(means, cell_size=32):
    grid = len(means)
    max_val = max(max(row) for row in means) or 1
    svg = f'<svg width="{grid * cell_size}" height="{grid * cell_size}">'
    for i, row in enumerate(means):
        for j, val in enumerate(row):
            intensity = val / max_val
            r = int(255 * intensity)
            b = int(255 * (1 - intensity))
            svg += f'<rect x="{j * cell_size}" y="{i * cell_size}" width="{cell_size - 1}" height="{cell_size - 1}" fill="rgb({r},60,{b})" />'
    svg += '</svg>'
    return svg


def interpret_uniformity(uniformity):
    if uniformity > 0.7:
        return (
            "Differences are spread evenly across the photo",
            "More consistent with a global cause — different exposure, lighting, or recompression "
            "— rather than a deliberate, localized edit."
        )
    elif uniformity > 0.4:
        return (
            "Differences are somewhat concentrated in specific areas",
            "A mix of spread-out and localized difference. Check the difference map for which "
            "regions stand out most."
        )
    return (
        "Differences are heavily concentrated in specific regions",
        "A few small areas differing a lot — rather than the whole photo differing a little — is "
        "more consistent with a targeted, deliberate edit than a global lighting/compression difference."
    )


# ---------- Main comparison pipeline ----------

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

    # SSIM + diff map
    score, diff = ssim(gray_a, gray_b, full=True)
    diff_uint8 = (diff * 255).astype("uint8")
    diff_inverted = 255 - diff_uint8
    diff_heatmap = cv2.applyColorMap(diff_inverted, cv2.COLORMAP_JET)
    diff_b64 = cv2_to_base64(diff_heatmap)

    # Uniformity grid
    grid_means, region_mean, region_std, uniformity = compute_regional_uniformity(diff_inverted, grid=6)
    grid_svg = render_grid_svg(grid_means)

    # Optical flow (local displacement)
    flow = cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    avg_displacement = float(np.mean(magnitude))
    max_displacement = float(np.max(magnitude))
    displacement_hist_svg = render_generic_histogram_svg(magnitude, buckets=40, color="#f59e0b")

    mag_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    flow_heatmap = cv2.applyColorMap(mag_normalized, cv2.COLORMAP_JET)
    flow_b64 = cv2_to_base64(flow_heatmap)

    # Composition (color/tone) analysis
    composition = compute_composition_change(cv_a, cv_b)

    # Transformation (geometry) analysis
    diagonal_px = float(np.sqrt(target_size[0] ** 2 + target_size[1] ** 2))
    transformation = compute_transformation_change(gray_a, gray_b, avg_displacement, diagonal_px)

    # Base64 originals for slider
    orig_b64 = pil_to_base64(a_resized)
    edited_b64 = pil_to_base64(b_resized)

    return {
        "ssim_score": round(float(score), 4),
        "diff_image_b64": diff_b64,
        "avg_displacement_px": round(avg_displacement, 3),
        "max_displacement_px": round(max_displacement, 3),
        "flow_image_b64": flow_b64,
        "displacement_hist_svg": displacement_hist_svg,
        "compared_size": target_size,
        "region_mean": region_mean,
        "region_std": region_std,
        "uniformity": uniformity,
        "grid_svg": grid_svg,
        "composition": composition,
        "transformation": transformation,
        "orig_b64": orig_b64,
        "edited_b64": edited_b64,
    }


def interpret_comparison(result):
    score = result["ssim_score"]
    if score > 0.95:
        headline = "Images are nearly identical"
        explanation = "Very high structural similarity — almost no detectable difference overall."
    elif score > 0.80:
        headline = "Minor differences detected"
        explanation = "Some regions differ — could be small edits, compression, or minor color/brightness shifts."
    elif score > 0.50:
        headline = "Moderate differences detected"
        explanation = "A meaningful portion of the image has changed between the two versions."
    else:
        headline = "Significant differences detected"
        explanation = "The two images differ substantially in structure — usually indicates deliberate editing."
    return headline, explanation


# ---------- Routes ----------

@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <html><head><title>nErv Photo Analysis</title>{PAGE_STYLE}</head>
    <body>
        <h1>📷 nErv Photo Analysis</h1>

        <div class="card">
            <h2>Single photo check</h2>
            <p class="muted">Upload one photo to check its metadata and brightness patterns.</p>
            <form action="/analyze-readable" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required>
                <br><br>
                <button type="submit" class="btn" style="border:none; cursor:pointer;">Analyze</button>
            </form>
        </div>

        <div class="card">
            <h2>Compare two photos</h2>
            <p class="muted">Upload an original and an edited version to see exactly what changed.</p>
            <form action="/compare" method="post" enctype="multipart/form-data">
                <label>Original:</label><br>
                <input type="file" name="file_a" accept="image/*" required>
                <br><br>
                <label>Edited / suspected version:</label><br>
                <input type="file" name="file_b" accept="image/*" required>
                <br><br>
                <button type="submit" class="btn" style="border:none; cursor:pointer;">Compare</button>
            </form>
        </div>
    </body></html>
    """


@app.post("/analyze-readable", response_class=HTMLResponse)
async def analyze_readable(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    exif_data = image.getexif()
    has_exif = len(exif_data) > 0
    tag_count = len(exif_data)
    exif_headline, exif_explanation = interpret_exif(has_exif, tag_count)

    hist_result = analyze_histogram(image)
    hist_headline, hist_explanation = interpret_histogram(hist_result)
    gray_histogram = image.convert("L").histogram()
    histogram_svg = render_histogram_svg(gray_histogram)

    flag_color = "#dc2626" if hist_result["flags"] else "#16a34a"
    exif_color = "#16a34a" if has_exif and tag_count >= 8 else ("#f59e0b" if has_exif else "#dc2626")

    return f"""
    <html><head><title>Analysis Result</title>{PAGE_STYLE}</head>
    <body>
        <h1>📷 Analysis Result</h1>
        <div class="card">
            <h2>File info</h2>
            <p class="muted">
                <b>Filename:</b> {file.filename}<br>
                <b>Format:</b> {image.format} &nbsp;|&nbsp; <b>Dimensions:</b> {image.size[0]} × {image.size[1]} px<br>
                <b>Color mode:</b> {image.mode}
            </p>
        </div>
        <div class="card">
            <h2>Camera metadata (EXIF) <span class="badge" style="background:{exif_color};">{tag_count} fields</span></h2>
            <p><b>{exif_headline}</b></p>
            <p class="muted">{exif_explanation}</p>
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">has_exif: {has_exif}<br>exif_tag_count: {tag_count}<br>method: PIL Image.getexif()</div>
            </details>
        </div>
        <div class="card">
            <h2>Brightness analysis <span class="badge" style="background:{flag_color};">{"Flagged" if hist_result["flags"] else "Clean"}</span></h2>
            <p><b>{hist_headline}</b></p>
            <p class="muted">{hist_explanation}</p>
            {histogram_svg}
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">
                    black_clipped_pct: {hist_result['black_clipped_pct']}%<br>
                    white_clipped_pct: {hist_result['white_clipped_pct']}%<br>
                    spike_ratio: {hist_result['spike_ratio']}
                </div>
            </details>
        </div>
        <a href="/" style="color:#0070f3; font-weight:600; text-decoration:none;">&larr; Analyze another photo</a>
    </body></html>
    """


@app.post("/compare", response_class=HTMLResponse)
async def compare_readable(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    contents_a = await file_a.read()
    contents_b = await file_b.read()
    image_a = Image.open(io.BytesIO(contents_a))
    image_b = Image.open(io.BytesIO(contents_b))

    result = compare_images(image_a, image_b)
    headline, explanation = interpret_comparison(result)
    uni_headline, uni_explanation = interpret_uniformity(result["uniformity"])
    comp_explanation = interpret_composition(result["composition"])
    trans_headline, trans_explanation = interpret_transformation(result["transformation"])

    score = result["ssim_score"]
    badge_color = "#16a34a" if score > 0.95 else ("#f59e0b" if score > 0.80 else "#dc2626")
    c = result["composition"]
    t = result["transformation"]
    w, h = result["compared_size"]

    return f"""
    <html><head><title>Comparison Result</title>{PAGE_STYLE}</head>
    <body>
        <h1>🔍 Comparison Result</h1>

        <div class="card">
            <h2>Original vs Edited</h2>
            <p class="muted">Drag the slider left/right to compare.</p>
            <div style="position:relative; display:flex; justify-content:space-between; max-width:{w}px; font-weight:700; font-size:0.85rem; margin-bottom:0.3rem;">
                <span style="color:#0070f3;">ORIGINAL</span>
                <span style="color:#dc2626;">EDITED</span>
            </div>
            <div id="slider-container" style="position:relative; width:100%; max-width:{w}px; aspect-ratio:{w}/{h}; overflow:hidden; border-radius:8px; background:#000;">
                <img src="data:image/jpeg;base64,{result['orig_b64']}" style="position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block;">
                <div id="edited-clip" style="position:absolute; inset:0; width:100%; height:100%; clip-path: inset(0 0 0 50%);">
                    <img src="data:image/jpeg;base64,{result['edited_b64']}" style="width:100%; height:100%; object-fit:cover; display:block;">
                </div>
                <div id="divider-line" style="position:absolute; top:0; bottom:0; left:50%; width:2px; background:white; box-shadow:0 0 6px rgba(0,0,0,0.6);"></div>
            </div>
            <input type="range" id="slider-input" min="0" max="100" value="50" style="width:100%; max-width:{w}px; margin-top:0.6rem;">
            <script>
                const sliderInput = document.getElementById('slider-input');
                const editedClip = document.getElementById('edited-clip');
                const dividerLine = document.getElementById('divider-line');
                sliderInput.addEventListener('input', function() {{
                    editedClip.style.clipPath = 'inset(0 0 0 ' + this.value + '%)';
                    dividerLine.style.left = this.value + '%';
                }});
            </script>
        </div>

        <div class="card">
            <h2>Overall similarity <span class="badge" style="background:{badge_color};">{score}</span></h2>
            <p><b>{headline}</b></p>
            <p class="muted">{explanation}</p>
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">
                    ssim_score: {result['ssim_score']} (0-1 scale, 1 = identical)<br>
                    compared_at: {w} × {h} px<br>
                    orientation-corrected: yes &nbsp;|&nbsp; aspect-preserved: yes (center-crop, no squish)
                </div>
            </details>
        </div>

        <div class="card">
            <h2>Composition &amp; Color Edits <span class="badge" style="background:#7c3aed;">{c['composition_change_pct']}% change</span></h2>
            <p class="muted">{comp_explanation}</p>
            <div class="metric-row"><span>Brightness</span><span>{c['brightness_a']} &rarr; {c['brightness_b']} ({c['brightness_pct']:+}%)</span></div>
            <div class="metric-row"><span>Contrast</span><span>{c['contrast_a']} &rarr; {c['contrast_b']} ({c['contrast_pct']:+}%)</span></div>
            <div class="metric-row"><span>Saturation</span><span>{c['saturation_a']} &rarr; {c['saturation_b']} ({c['saturation_pct']:+}%)</span></div>
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">
                    Brightness = mean grayscale luminance<br>
                    Contrast = std deviation of grayscale luminance<br>
                    Saturation = mean of HSV Saturation channel<br>
                    composition_change_pct = average of |%change| across the three metrics
                </div>
            </details>
        </div>

        <div class="card">
            <h2>Transformation &amp; Geometry Edits <span class="badge" style="background:#dc2626;">{t['transformation_change_pct']}% change</span></h2>
            <p><b>{trans_headline}</b></p>
            <p class="muted">{trans_explanation}</p>
            {"<div class='metric-row'><span>Horizontal scale</span><span>" + str(t['scale_x']) + "x</span></div><div class='metric-row'><span>Vertical scale</span><span>" + str(t['scale_y']) + "x</span></div><div class='metric-row'><span>Rotation</span><span>" + str(t['rotation_deg']) + "&deg;</span></div>" if t['affine_found'] else ""}
            <div class="metric-row"><span>Local pixel displacement</span><span>{t['local_displacement_pct']}% of image diagonal</span></div>
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">
                    method: ORB keypoints + BFMatcher + estimateAffinePartial2D (RANSAC)<br>
                    scale_x/scale_y: 1.0 = no change, &gt;1 = stretched, &lt;1 = squeezed<br>
                    global_stretch_pct: {t['global_stretch_pct']}% (from affine scale)<br>
                    local_displacement_pct: {t['local_displacement_pct']}% (from optical flow, relative to image diagonal)<br>
                    transformation_change_pct: average of the two above
                </div>
            </details>
        </div>

        <div class="card">
            <h2>Difference map</h2>
            <p class="muted">Brighter/warmer colors show regions with more structural difference.</p>
            <img class="result-img" src="data:image/png;base64,{result['diff_image_b64']}" alt="Difference heatmap">
        </div>

        <div class="card">
            <h2>Uniformity analysis <span class="badge" style="background:#0070f3;">{result['uniformity']}</span></h2>
            <p><b>{uni_headline}</b></p>
            <p class="muted">{uni_explanation}</p>
            <p class="muted" style="font-size:0.85rem;">Each square is one region — brighter/red squares had more difference than blue squares.</p>
            {result['grid_svg']}
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">
                    region_mean: {result['region_mean']} &nbsp;|&nbsp; region_std: {result['region_std']}<br>
                    uniformity_score: {result['uniformity']} (1 - std/mean, clamped 0-1)
                </div>
            </details>
        </div>

        <div class="card">
            <h2>Pixel movement (local stretch/shift map)</h2>
            <p class="muted">Average displacement: <b>{result['avg_displacement_px']} px</b> &nbsp;|&nbsp; Max: <b>{result['max_displacement_px']} px</b></p>
            <img class="result-img" src="data:image/png;base64,{result['flow_image_b64']}" alt="Optical flow heatmap">
            <p class="muted" style="margin-top:1rem;">Distribution of displacement across the whole photo:</p>
            {result['displacement_hist_svg']}
            <details><summary>▸ Show technical details</summary>
                <div class="tech-box">method: cv2.calcOpticalFlowFarneback (dense optical flow)</div>
            </details>
        </div>

        <a href="/" style="color:#0070f3; font-weight:600; text-decoration:none;">&larr; Analyze more photos</a>
    </body></html>
    """


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    basic_info = {"filename": file.filename, "format": image.format, "size": image.size, "mode": image.mode}
    exif_data = image.getexif()
    exif_report = {"has_exif": len(exif_data) > 0, "exif_tag_count": len(exif_data)}
    hist_result = analyze_histogram(image)
    return {"basic_info": basic_info, "exif": exif_report, "histogram": hist_result}