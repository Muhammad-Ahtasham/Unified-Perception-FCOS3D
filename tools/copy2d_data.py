import os
import shutil

# Mapping from lidar name to camera prefix
mapping = {
    "innovusion_lidar_front": "Camera_8",
    "innovusion_lidar_front4": "Camera_9",
    "innovusion_lidar_front2": "Camera_10",
    "innovusion_lidar_front3": "Camera_11",
}

# Directories
destination_3d_dir = "/data8t_1/anas/NEW_1/cam_8_threshold_cleaned_and_removed"  # Where 3D JSONs are 
source_2d_dir = "/data8t_1/anas/NEW_1/0910"  # Where 2D JSONs, images, etc. live


# List all 3D JSONs
three_d_json_files = [
    f for f in os.listdir(destination_3d_dir) 
    if f.endswith(".json")
]

# List all files in source (2D JSON, images, possibly pcd, etc.)
source_files = os.listdir(source_2d_dir)

for json_3d_filename in three_d_json_files:
   
    base_name_3d = os.path.splitext(json_3d_filename)[0]  # remove .json
    parts = base_name_3d.split(".")


    if len(parts) < 3:
        print(f"Skipping '{json_3d_filename}' because it doesn't match expected pattern.")
        continue

    bag_part = parts[0]  
    no_part = parts[1]   
    lidar_part = parts[2]  

    # camer prefix match
    camera_prefix = None
    for lidar_key, cam_prefix in mapping.items():
        if lidar_part == lidar_key:
            camera_prefix = cam_prefix
            break

    if not camera_prefix:
        # just a random check
        print(f"No camera prefix mapping for '{lidar_part}'. Skipping.")
        continue


    two_d_pattern = f"{bag_part}.{no_part}.{camera_prefix}"

    matched_files = [
        f for f in source_files
        if two_d_pattern in f  # This ensures both bag+no and camera prefix are matched
    ]

    if not matched_files:
        print(f"No 2D matches found for 3D JSON '{json_3d_filename}'.")
        continue

    print(f"Found matches for {json_3d_filename}: {matched_files}")
    
    # Copy them over
    for match_file in matched_files:
        src_path = os.path.join(source_2d_dir, match_file)
        # Decide if you want to copy into `destination_3d_dir` or somewhere else:
        dest_path = os.path.join(destination_3d_dir, match_file)
        
        if not os.path.exists(src_path):
            print(f"Skipping file '{match_file}' as it does not exist in source.")
            continue
        
        try:
            shutil.copy2(src_path, dest_path)
            print(f"Copied '{match_file}' -> '{dest_path}'")
        except Exception as e:
            print(f"Error copying '{match_file}' to '{dest_path}': {e}")

print("All done.")
