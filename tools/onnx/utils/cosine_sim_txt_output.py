import json
import re
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

# === Load Detection Files ===
with open('/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/epoch_80_no_DCN_test_structural.txt', "r", encoding="utf-8") as f:
    onnx_text = f.read()

with open('/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/nuscenes_mini/debug/epoch_80_no_DCN_ONNX_full_output_structural.txt', "r", encoding="utf-8") as f:
    torch_text = f.read()

# === Output Setup ===
output_dir = "./tools/onnx/results/"
os.makedirs(output_dir, exist_ok=True)
report_path = os.path.join(output_dir, "cosine_similarity_report_testvsonnx.txt")

# === Robust Parser ===
def parse_detections_line_by_line(text):
    lines = text.splitlines()
    image_detections = {}
    current_filename = None
    collecting = False
    buffer = []

    def flush(current_filename, buffer):
        if current_filename and buffer:
            try:
                json_text = "\n".join(buffer).replace("'", '"')
                json_text = (json_text
                             .replace("False", "false")
                             .replace("True", "true")
                             .replace("None", "null"))
                detections = json.loads(json_text)
                image_detections[current_filename] = detections
            except json.JSONDecodeError:
                pass

    for line in lines:
        if line.startswith("=== Detections for Image:"):
            flush(current_filename, buffer)
            buffer = []
            collecting = False
            path = line.split(":", 1)[-1].strip().strip("= ")
            current_filename = path.split("/")[-1]
        elif line.strip() == "--- Detections ---":
            collecting = True
            buffer = []
        elif collecting:
            buffer.append(line)

    flush(current_filename, buffer)
    return image_detections

# === Vectorizer ===
def flatten_detection(d):
    return d['bbox'] + d['dimensions'] + d['location'] + [d['alpha'], d['rotation_y'], d['score']]

# === Param Names ===
param_names = [
    "bbox[0]", "bbox[1]", "bbox[2]", "bbox[3]",
    "dim[0]", "dim[1]", "dim[2]",
    "loc[0]", "loc[1]", "loc[2]",
    "alpha", "rotation_y", "score"
]

# === Parse logs ===
onnx_detections = parse_detections_line_by_line(onnx_text)
torch_detections = parse_detections_line_by_line(torch_text)

onnx_imgs  = set(onnx_detections.keys())
torch_imgs = set(torch_detections.keys())
common_images = sorted(onnx_imgs & torch_imgs)

# --- Images that do not have matched output (presence/absence mismatch) ---
only_in_torch = sorted(torch_imgs - onnx_imgs)
only_in_onnx  = sorted(onnx_imgs - torch_imgs)

# Track mismatches among common images
count_mismatch = []          # [(fname, onnx_count, torch_count)]
one_side_zero  = []          # [(fname, onnx_count, torch_count)]

# === Global accumulators ===
cosine_accumulator = defaultdict(list)
abs_error_accumulator = defaultdict(list)

with open(report_path, "w", encoding="utf-8") as f:
    # ---- Header: unmatched presence ----
    f.write("=== Unmatched Images (Presence Mismatch) ===\n")
    if only_in_torch:
        f.write("[Present only in Torch]\n")
        for name in only_in_torch:
            f.write(f"  - {name}\n")
    else:
        f.write("[Present only in Torch] None\n")

    if only_in_onnx:
        f.write("[Present only in ONNX]\n")
        for name in only_in_onnx:
            f.write(f"  - {name}\n")
    else:
        f.write("[Present only in ONNX] None\n")
    f.write("\n")

    # ---- Main per-image section ----
    for fname in common_images:
        dets_onnx = onnx_detections[fname]
        dets_torch = torch_detections[fname]
        count_onnx = len(dets_onnx)
        count_torch = len(dets_torch)

        if count_onnx != count_torch:
            count_mismatch.append((fname, count_onnx, count_torch))
        if (count_onnx == 0) != (count_torch == 0):
            one_side_zero.append((fname, count_onnx, count_torch))

        f.write(f"{fname}\n")
        f.write(f"Detections — ONNX: {count_onnx}, Torch: {count_torch}\n")

        if count_onnx == 0 and count_torch == 0:
            f.write("No detections from either model. Skipped similarity calculation.\n\n")
            continue

        min_len = min(count_onnx, count_torch)
        per_param_cosine = defaultdict(list)
        per_param_abs_err = defaultdict(list)

        for i in range(min_len):
            if 'bbox' in dets_onnx[i] and 'bbox' in dets_torch[i]:
                vec1 = flatten_detection(dets_onnx[i])
                vec2 = flatten_detection(dets_torch[i])
                for j in range(len(param_names)):
                    per_param_cosine[j].append((vec1[j], vec2[j]))
                    per_param_abs_err[j].append(abs(vec1[j] - vec2[j]))

        image_cosine_result = {}
        image_abs_err_result = {}

        for j in range(len(param_names)):
            vecs = per_param_cosine[j]
            if vecs:
                x = np.array([v[0] for v in vecs]).reshape(-1, 1)
                y = np.array([v[1] for v in vecs]).reshape(-1, 1)
                if np.all(x == 0) and np.all(y == 0):
                    cos_sim = 1.0
                else:
                    cos_sim = cosine_similarity(x.T, y.T)[0][0]
                abs_err = float(np.mean(per_param_abs_err[j])) if per_param_abs_err[j] else 0.0
            else:
                cos_sim = 0.0
                abs_err = 0.0

            image_cosine_result[j] = cos_sim
            image_abs_err_result[j] = abs_err
            cosine_accumulator[j].append(cos_sim)
            abs_error_accumulator[j].append(abs_err)

        avg_sim = sum(image_cosine_result.values()) / len(image_cosine_result) if image_cosine_result else 0.0

        for j in range(len(param_names)):
            name = param_names[j]
            f.write(f"{name:<12}: CosSim = {image_cosine_result[j]:.4f} | AbsErr = {image_abs_err_result[j]:.4f}\n")

        f.write(f"Mean Similarity (Cosine): {avg_sim:.4f}\n\n")

    # ---- Summary of mismatches ----
    f.write("=== Detection Count Mismatches (Common Images) ===\n")
    if count_mismatch:
        for fname, co, ct in count_mismatch:
            f.write(f"{fname}: ONNX={co} vs Torch={ct}\n")
    else:
        f.write("None\n")
    f.write("\n")

    f.write("=== One-Sided Detections (Zero vs Non-Zero) ===\n")
    if one_side_zero:
        for fname, co, ct in one_side_zero:
            side = "ONNX" if co == 0 else "Torch"
            f.write(f"{fname}: {side} has 0, other has {max(co, ct)}\n")
    else:
        f.write("None\n")
    f.write("\n")

    # === Final Summary ===
    f.write("=== Mean Metrics Across All Valid Images ===\n")
    for j in range(len(param_names)):
        mean_cos = sum(cosine_accumulator[j]) / len(cosine_accumulator[j]) if cosine_accumulator[j] else 0.0
        mean_abs = sum(abs_error_accumulator[j]) / len(abs_error_accumulator[j]) if abs_error_accumulator[j] else 0.0
        f.write(f"{param_names[j]:<12}: Mean CosSim = {mean_cos:.4f} | Mean AbsErr = {mean_abs:.4f}\n")

print(f"✅ Final report generated at: {report_path}")
