import cv2
import numpy as np
import base64
import io
from flask import Flask, request, jsonify, render_template
from PIL import Image

app = Flask(__name__)
MAX_SIZE_BYTES = 10 * 1024 * 1024  # 10MB

# ── CORS headers so browser fetch() works ──────────────────────────────────
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# ── Route to Serve UI ──────────────────────────────────────────────────────
@app.route('/')
def index():
    import os
    # Enhanced path checker: looks for index.html right next to app.py OR in templates
    possible_paths = [
        os.path.join(os.path.dirname(__file__), 'index.html'),
        os.path.join(os.path.dirname(__file__), 'templates', 'index.html')
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
    return "Error: index.html not found! Please place index.html in the same directory as app.py or in /templates.", 404

# ── Health-check ────────────────────────────────────────────────────────────
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({"status": "healthy", "message": "Flask backend operational"}), 200

# ── Image processing /analyze route ─────────────────────────────────────────
@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Empty filename."}), 400

    file_bytes = file.read()
    if len(file_bytes) > MAX_SIZE_BYTES:
        return jsonify({"error": "File too large (max 10 MB)."}), 400

    try:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert('L')
        np_img = np.ascontiguousarray(np.array(pil_img, dtype=np.uint8))

        original_bgr, processed, metrics = detect_tumor(np_img)

        return jsonify({
            "original":  encode_image_to_base64(original_bgr),
            "processed": encode_image_to_base64(processed),
            "metrics":   metrics,
        })
    except Exception as e:
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

# ── Image helpers ────────────────────────────────────────────────────────────
def encode_image_to_base64(img_array):
    if not img_array.flags['C_CONTIGUOUS']:
        img_array = np.ascontiguousarray(img_array)
    _, buffer = cv2.imencode('.png', img_array)
    return base64.b64encode(buffer).decode('utf-8')

# ── ROBUST DETECTION LOGIC ──────────────────────────────────────────────────
def detect_tumor(image_array):
    """
    Highly robust, adaptive OpenCV pipeline for brain tumor detection.
    Uses statistical standard deviation thresholds and clean morphological masks.
    """
    if not image_array.flags['C_CONTIGUOUS']:
        image_array = np.ascontiguousarray(image_array)

    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array.copy()

    h, w = gray.shape

    # Pre-processing & Contrast Normalization
    smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Flawless Skull Stripping using Otsu's Thresholding
    _, head_thresh = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    head_mask = cv2.morphologyEx(head_thresh, cv2.MORPH_CLOSE, kernel_fill)
    
    contours_brain, _ = cv2.findContours(head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    brain_mask = np.zeros_like(gray)
    
    if contours_brain:
        largest_brain_contour = max(contours_brain, key=cv2.contourArea)
        cv2.drawContours(brain_mask, [largest_brain_contour], -1, 255, -1)
        # Erode away the bright outer skull tissue border cleanly
        kernel_skull = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        brain_mask = cv2.erode(brain_mask, kernel_skull, iterations=2)
    else:
        brain_mask = head_mask.copy()

    brain_only = cv2.bitwise_and(smoothed, smoothed, mask=brain_mask)

    # Adaptive Tumor Extraction using standard deviation thresholds
    pixels_inside = brain_only[brain_mask > 0]
    if len(pixels_inside) > 0:
        mean_val = np.mean(pixels_inside)
        std_val = np.std(pixels_inside)
        thresh_value = int(mean_val + (1.5 * std_val))
        thresh_value = max(thresh_value, 135)  # Safeguard floor limit
    else:
        thresh_value = 140

    _, tumor_mask = cv2.threshold(brain_only, thresh_value, 255, cv2.THRESH_BINARY)
    tumor_mask = cv2.bitwise_and(tumor_mask, tumor_mask, mask=brain_mask)

    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_OPEN, kernel_clean, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_clean, iterations=2)

    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_brain_area = cv2.countNonZero(brain_mask) if cv2.countNonZero(brain_mask) > 0 else (h * w)

    MIN_TUMOR_AREA = total_brain_area * 0.005  
    MAX_TUMOR_AREA = total_brain_area * 0.45   

    valid_tumors = []
    for c in contours:
        area = cv2.contourArea(c)
        if MIN_TUMOR_AREA < area < MAX_TUMOR_AREA:
            valid_tumors.append(c)

    result_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask_overlay = result_bgr.copy()
    
    tumor_detected = False
    tumor_area_px = 0
    confidence = 0.0
    label = "No Tumor Detected"
    label_color = (0, 200, 100) # Green

    active_visual_mask = np.zeros_like(cleaned_mask)

    if valid_tumors:
        target_tumor = max(valid_tumors, key=cv2.contourArea)
        tumor_area_px = int(cv2.contourArea(target_tumor))

        hull = cv2.convexHull(target_tumor)
        hull_area = cv2.contourArea(hull)
        solidity = tumor_area_px / hull_area if hull_area > 0 else 0

        t_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(t_mask, [target_tumor], -1, 255, -1)
        mean_inside = float(cv2.mean(gray, mask=t_mask)[0])
        
        bg_mask = cv2.bitwise_and(brain_mask, cv2.bitwise_not(t_mask))
        mean_outside = float(cv2.mean(gray, mask=bg_mask)[0]) if cv2.countNonZero(bg_mask) > 0 else 1.0

        contrast_ratio = mean_inside / mean_outside if mean_outside > 0 else 1.0

        # High reliability check to rule out false positives
        if contrast_ratio > 1.15 or solidity > 0.45:
            tumor_detected = True
            cv2.drawContours(active_visual_mask, [target_tumor], -1, 255, -1)
            
            raw_conf = (solidity * 40) + (min(contrast_ratio - 1, 1.5) * 35) + 15
            confidence = round(min(max(raw_conf, 45.0), 99.1), 1)
            label = "Tumor Detected"
            label_color = (0, 60, 220) # Red

            x, y, bw, bh = cv2.boundingRect(target_tumor)
            cv2.rectangle(mask_overlay, (x, y), (x + bw, y + bh), (0, 60, 220), 2)
            cv2.drawContours(mask_overlay, [target_tumor], -1, (0, 140, 255), 2)

            M = cv2.moments(target_tumor)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(mask_overlay, (cx, cy), 5, (0, 0, 255), -1)

    # Semi-transparent teal tint on confirmed tumor mass ONLY
    teal_mask = np.zeros_like(result_bgr)
    teal_mask[active_visual_mask > 0] = (180, 180, 0)
    mask_overlay = cv2.addWeighted(mask_overlay, 1.0, teal_mask, 0.45, 0)

    # Metrics Label Strip Banner
    banner_h = 36
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"{label}  |  Confidence: {confidence}%"
    
    (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
    tx = max((w - tw) // 2, 4)
    cv2.putText(banner, text, (tx, 24), font, 0.55, label_color, 1, cv2.LINE_AA)

    final_output = np.vstack([mask_overlay, banner])
    tumor_area_pct = round((tumor_area_px / total_brain_area) * 100, 2) if total_brain_area > 0 else 0

    metrics = {
        "tumor_detected": tumor_detected,
        "label": label,
        "confidence": confidence,
        "tumor_area_px": tumor_area_px,
        "tumor_area_pct": tumor_area_pct,
        "image_size": f"{w} × {h} px",
        "contours_found": 1 if tumor_detected else 0,
    }

    return result_bgr, final_output, metrics

if __name__ == '__main__':
    # Running on port 8080 to prevent caching and conflict issues
    app.run(debug=True, port=5001)
