import os
import json

def filter_3d_annotations(json_2d, json_3d):

    track_ids_2d = {anno["TrackID"] for anno in json_2d["annos"]}
    track_ids_3d = {anno["TrackID"] for anno in json_3d}
    missing_track_ids = track_ids_2d - track_ids_3d  # Find TrackIDs in 2D JSON but not in 3D JSON
    filtered_3d = [anno for anno in json_3d if anno["TrackID"] in track_ids_2d]
    return filtered_3d, missing_track_ids

def process_json_files(input_dir_2d, input_dir_3d, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Sorting the files in two dirs
    json_files_2d = sorted([f for f in os.listdir(input_dir_2d) if f.endswith(".json") and "Camera" in f])
    json_files_3d = sorted([f for f in os.listdir(input_dir_3d) if f.endswith(".json")])

    missing_files_log = []  # List to log 2D JSON files with missing TrackIDs

    for json_file_2d in json_files_2d:
        try:
            # Identify corresponding 3D JSON 
            base_name = json_file_2d.split(".Camera_")[0]  
            camera_id = json_file_2d.split(".Camera_")[1].split(".")[0] 

            # Mapping logic for code
            camera_to_3d_suffix = {
                "8": "innovusion_lidar_front",
                "9": "innovusion_lidar_front4",
                "10": "innovusion_lidar_front2",
                "11": "innovusion_lidar_front3",
            }

            if camera_id not in camera_to_3d_suffix:
                print(f"Camera ID {camera_id} not recognized in {json_file_2d}. Skipping...")
                continue

            # Construct the corresponding 3D JSON filename
            lidar_suffix = camera_to_3d_suffix[camera_id]
            matched_3d_file = next(
                (f for f in json_files_3d if base_name in f and lidar_suffix in f),
                None
            )

            if not matched_3d_file:
                print(f"No matching 3D JSON found for {json_file_2d}. Skipping...")
                continue

            # Load the 2D JSON
            with open(os.path.join(input_dir_2d, json_file_2d), "r") as f2d:
                json_2d = json.load(f2d)

            # Load the corresponding 3D JSON
            with open(os.path.join(input_dir_3d, matched_3d_file), "r") as f3d:
                json_3d = json.load(f3d)

            
            filtered_json_3d, missing_track_ids = filter_3d_annotations(json_2d, json_3d)

            # If there are missing TrackIDs, log and skip saving the 3D JSON
            if missing_track_ids:
                missing_files_log.append({
                    "2D JSON": json_file_2d,
                    "Missing TrackIDs": list(missing_track_ids)
                })
                print(f"Skipping: {matched_3d_file} (Missing TrackIDs: {missing_track_ids})")
                continue

            # Save the filtered 3D JSON
            output_path = os.path.join(output_dir, matched_3d_file)
            with open(output_path, "w") as fout:
                json.dump(filtered_json_3d, fout, indent=4)

            print(f"Processed: {json_file_2d} -> {matched_3d_file}")
        except Exception as e:
            print(f"Error processing {json_file_2d}: {e}")

    # Log missing TrackIDs and saved them in log files
    if missing_files_log:
        missing_log_path = os.path.join(output_dir, "missing_track_ids.log")
        with open(missing_log_path, "w") as log_file:
            json.dump(missing_files_log, log_file, indent=4)
        print(f"Missing TrackIDs logged in {missing_log_path}")

# Just give the path for converted jsons
input_dir_2d = "/data8t_1/shazil/第4次导出8549/Test-100-20240813-0930"
input_dir_3d = "/data8t_1/shazil/Test-100-20240813-0930"
output_dir = "/data8t_1/shazil/clean/conv_new"

process_json_files(input_dir_2d, input_dir_3d, output_dir)
