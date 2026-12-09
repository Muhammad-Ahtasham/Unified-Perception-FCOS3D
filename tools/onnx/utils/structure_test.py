import os

input_dir = "/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/test/pred_instances_3d"  
output_path = "/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/epoch_80_no_DCN_torch.txt"
image_base_path = "/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/data/mini-nuscenes"

# Collect and sort the .txt files by index (extracted from filename)
def extract_index(filename):
    return int(filename.split('_')[1])  # e.g., 'idx_00002_...' → 2

txt_files = sorted(
    [f for f in os.listdir(input_dir) if f.endswith(".txt")],
    key=extract_index
)

with open(output_path, 'w') as out_file:
    for filename in txt_files:
        sample_index = extract_index(filename)
        img_filename = filename.split('_', 2)[-1].replace('.txt', '') + ".jpg"
        image_path = os.path.join(image_base_path, img_filename)

        file_path = os.path.join(input_dir, filename)
        with open(file_path, 'r') as f:
            content = f.read().strip()

        out_file.write(f"# --- SAMPLE INDEX: {sample_index} ---\n")
        out_file.write(f"# IMAGE PATH: {image_path}\n")
        out_file.write(content + "\n\n" if content else "# EMPTY FILE\n\n")
