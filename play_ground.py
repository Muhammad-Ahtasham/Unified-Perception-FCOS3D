import os
from copy import deepcopy
from mmengine import load, dump

src_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/fusion_model_2K_val_set.pkl"
output_folder = "data/output"

# 1) Load original PKL
info = load(src_pkl)  # dict expected, with key 'data_list'

# 2) Subsample: keep every 3rd entry
orig_list = info.get('data_list', [])
reduced_list = [dat for i, dat in enumerate(orig_list) if i % 200 == 0]

# 3) Build new PKL dict (same keys, replace only data_list)
new_info = deepcopy(info)
new_info['data_list'] = reduced_list

# Optional: keep counts in metadata if it exists
if isinstance(new_info.get('metainfo', None), dict):
    new_info['metainfo']['num_samples'] = len(reduced_list)

# 4) Save with a descriptive name
os.makedirs(output_folder, exist_ok=True)
base = os.path.splitext(os.path.basename(src_pkl))[0]
out_pkl = os.path.join(output_folder, f"{base}_{len(reduced_list)}.pkl")

dump(new_info, out_pkl)
print(f"Saved: {out_pkl}\nOriginal: {len(orig_list)} samples → New: {len(reduced_list)} samples")
