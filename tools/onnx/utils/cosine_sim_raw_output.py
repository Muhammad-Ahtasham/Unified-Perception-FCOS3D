import os
import re
import numpy as np
from sklearn.metrics import mean_absolute_error

# === Configuration ===
pytorch_folder = "/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/raw_output/torch_raw_predictions"
onnx_folder = "/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/raw_output-nuscenes_mini/onnx_raw_predictions"
report_per_image = "./tools/onnx/results/raw_output-nuscenes_mini/tensor_similarity_report_per_image_onnxvstorch.txt"
report_summary = "./tools/onnx/results/raw_output-nuscenes_mini/tensor_similarity_report_onnxvstorch.txt"
keys_to_compare = ["cls_scores", "bbox_preds", "dir_cls_preds", "centernesses"]

# === Helper Functions ===

def cosine_similarity_custom(tensor1, tensor2):
    vec1, vec2 = tensor1.flatten(), tensor2.flatten()
    norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(vec1, vec2) / (norm1 * norm2)

def extract_tensor_array(obj, key="cls_scores", index=0):
    if isinstance(obj, dict) and key in obj:
        value = obj[key]
        if isinstance(value, list) and len(value) > index:
            return value[index]
    raise ValueError(f"Invalid structure or missing key '{key}'")

def extract_matching_key(filename):
    """Return common identifier for matching torch and onnx files."""
    return filename.replace("onnx_raw_", "").replace("torch_raw_", "")

def evaluate_tensor_similarity(pytorch_dir, onnx_dir, key, index=0, verbose=False, report_path=None):
    pt_files = os.listdir(pytorch_dir)
    onnx_files = os.listdir(onnx_dir)

    pt_map = {extract_matching_key(f): f for f in pt_files if f.endswith(".npy")}
    onnx_map = {extract_matching_key(f): f for f in onnx_files if f.endswith(".npy")}
    matched_keys = sorted(set(pt_map) & set(onnx_map))

    cosine_scores, mae_scores = [], []
    per_sample_results = []

    for key_id in matched_keys:
        pt_path = os.path.join(pytorch_dir, pt_map[key_id])
        onnx_path = os.path.join(onnx_dir, onnx_map[key_id])
        try:
            pt_tensor = np.load(pt_path, allow_pickle=True)
            onnx_tensor = np.load(onnx_path, allow_pickle=True)

            if isinstance(pt_tensor, np.ndarray) and pt_tensor.shape == ():
                pt_tensor = pt_tensor.item()
            if isinstance(onnx_tensor, np.ndarray) and onnx_tensor.shape == ():
                onnx_tensor = onnx_tensor.item()

            pt_array = extract_tensor_array(pt_tensor, key=key, index=index)
            onnx_array = extract_tensor_array(onnx_tensor, key=key, index=index)

            cosine = cosine_similarity_custom(pt_array, onnx_array)
            mae = mean_absolute_error(pt_array.flatten(), onnx_array.flatten())

            cosine_scores.append(cosine)
            mae_scores.append(mae)

            if verbose:
                line = f"{key_id}: CosSim = {cosine:.6f} | MAE = {mae:.6f}"
                print(line)
                per_sample_results.append(line)
        except Exception as e:
            print(f"Error comparing {key_id} ({key}): {e}")

    mean_cosine = np.mean(cosine_scores) if cosine_scores else 0.0
    mean_mae = np.mean(mae_scores) if mae_scores else 0.0

    if report_path:
        with open(report_path, "a") as f:
            if verbose:
                for line in per_sample_results:
                    f.write(line + "\n")
            f.write(f"\nKEY: {key}\n")
            f.write(f"Mean Cosine Similarity: {mean_cosine:.6f}\n")
            f.write(f"Mean MAE: {mean_mae:.6f}\n\n")

    return mean_cosine, mean_mae

# === Run Per-Image + Summary Report ===

# Clear previous reports
open(report_per_image, "w").close()
open(report_summary, "w").close()

for key in keys_to_compare:
    print(f"\n🔍 Comparing key: {key}")
    evaluate_tensor_similarity(
        pytorch_dir=pytorch_folder,
        onnx_dir=onnx_folder,
        key=key,
        index=0,
        verbose=True,
        report_path=report_per_image
    )
    evaluate_tensor_similarity(
        pytorch_dir=pytorch_folder,
        onnx_dir=onnx_folder,
        key=key,
        index=0,
        verbose=False,
        report_path=report_summary
    )

print(f"\n✅ Reports saved:\n- Per-image: {report_per_image}\n- Summary: {report_summary}")
