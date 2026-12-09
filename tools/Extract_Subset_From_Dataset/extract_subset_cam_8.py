import os
import json
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# Define the mapping between Camera IDs and Lidar Names
camera_to_lidar_mapping = {
    'Camera_8': 'innovusion_lidar_front',
}

# Define input and output directories
INPUT_DIR = Path('/data8t_1/anas/6k Data/2024-10-29-sampled_fcos_tosent/2024-10-29')  # Directory containing all files: 3D JSONs, 2D JSONs, PCDs, and images
OUTPUT_DIR = Path('/data8t_1/anas/CAM_8_SUBSET')  # Output directory for the subset

# Number of sets to extract
NUM_SETS = 100

# Supported image extensions
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def find_corresponding_files(file_name, all_files):
    """
    Given a 3D JSON filename, find the corresponding 2D JSON, image, and PCD files.
    This function is tailored to process only Camera_8 and works recursively.

    Args:
        file_name (Path): Path object of the 3D JSON file.
        all_files (list of Path): List containing all file paths within INPUT_DIR.

    Returns:
        dict or None: Dictionary containing paths to image, 2D JSON, 3D JSON, and PCD files if all are found.
                      Returns None if any corresponding file is missing.
    """
    # Example 3D JSON filename:
    # bag_01.no_00002.innovusion_lidar_front.1698305579.029007580.json
    parts = file_name.stem.split('.')
    if len(parts) < 5:
        print(f"Invalid filename format for {file_name.name}. Skipping.")
        return None  # Invalid filename format

    # Extract base components
    bag = parts[0]        # bag_01
    no = parts[1]         # no_00002
    lidar = parts[2]      # innovusion_lidar_front
    timestamp = parts[3]  # 1698305579

    # Ensure we're only processing Camera_8
    if lidar != camera_to_lidar_mapping['Camera_8']:
        print(f"File {file_name.name} is not associated with Camera_8. Skipping.")
        return None

    # Construct the common prefix for matching
    common_prefix = f"{bag}.{no}.Camera_8.{timestamp}"

    # Initialize variables to store corresponding files
    matching_json_2d = None
    matching_image = None
    matching_pcd = None

    # Iterate through all files to find matches
    for candidate in all_files:
        if candidate.stem.startswith(common_prefix):
            if candidate.suffix.lower() == '.json' and 'lidar' not in candidate.stem:
                matching_json_2d = candidate
            elif candidate.suffix.lower() in IMAGE_EXTENSIONS:
                matching_image = candidate
            elif candidate.suffix.lower() == '.pcd':
                matching_pcd = candidate

    # Find the corresponding PCD file based on the base filename
    # Assuming PCD has the same base as 3D JSON
    pcd_filename = file_name.with_suffix('.pcd')
    if pcd_filename in all_files:
        matching_pcd = pcd_filename
    else:
        print(f"PCD file {pcd_filename.name} not found for 3D JSON {file_name.name}")
        return None

    # Check if all corresponding files are found
    if matching_json_2d and matching_image and matching_pcd:
        return {
            'image': matching_image,
            'json_2d': matching_json_2d,
            'json_3d': file_name,
            'pcd': matching_pcd
        }
    else:
        missing = []
        if not matching_json_2d:
            missing.append('2D JSON')
        if not matching_image:
            missing.append('Image')
        if not matching_pcd:
            missing.append('PCD')
        print(f"Missing files for {file_name.name}: {', '.join(missing)}")
        return None


def collect_all_sets():
    """
    Collect all complete sets of (Image, 2D JSON, 3D JSON, PCD).
    Returns a list of dictionaries containing the file paths.
    """
    # Recursively gather all files within INPUT_DIR and its subdirectories
    all_files = list(INPUT_DIR.rglob('*'))
    print(f"Total files found in input directory and subdirectories: {len(all_files)}")

    # Filter 3D JSON files based on naming convention
    # Assuming 3D JSON files contain 'lidar' in their filename and are associated with Camera_8
    all_3d_jsons = [f for f in all_files if f.is_file() and f.suffix.lower() == '.json' and 'lidar' in f.stem]
    print(f"Found {len(all_3d_jsons)} 3D JSON files associated with Camera_8.")

    all_sets = []
    for json_file in tqdm(all_3d_jsons, desc="Finding corresponding files"):
        corresponding_set = find_corresponding_files(json_file, all_files)
        if corresponding_set:
            all_sets.append(corresponding_set)

    print(f"Total complete sets found for Camera_8: {len(all_sets)}")
    return all_sets


def select_random_sets(all_sets, num_sets):
    """
    Randomly select a specified number of sets from the collected sets.

    Args:
        all_sets (list of dict): List containing dictionaries of file paths.
        num_sets (int): Number of sets to select.

    Returns:
        list of dict: Randomly selected sets.
    """
    if len(all_sets) < num_sets:
        print(f"Requested {num_sets} sets, but only {len(all_sets)} available.")
        return all_sets
    return random.sample(all_sets, num_sets)


def copy_sets(selected_sets, output_dir):
    """
    Copy all files from the selected sets into the output directory without renaming.

    Args:
        selected_sets (list of dict): List containing dictionaries of file paths.
        output_dir (Path): Path object of the output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Copying {len(selected_sets)} sets to {output_dir}...")

    for idx, file_set in enumerate(tqdm(selected_sets, desc="Copying files")):
        try:
            # Copy the files without renaming
            shutil.copy2(file_set['image'], output_dir / file_set['image'].name)
            shutil.copy2(file_set['json_2d'], output_dir / file_set['json_2d'].name)
            shutil.copy2(file_set['json_3d'], output_dir / file_set['json_3d'].name)
            shutil.copy2(file_set['pcd'], output_dir / file_set['pcd'].name)
        except Exception as e:
            print(f"Error copying files for set {idx + 1}: {e}")
            continue

    print(f"All {len(selected_sets)} sets have been copied to {output_dir}.")


def main():
    # Collect all complete sets
    all_sets = collect_all_sets()

    if not all_sets:
        print("No complete sets found for Camera_8. Exiting.")
        return

    # Ensure there are at least NUM_SETS available
    available_sets = len(all_sets)
    sets_to_extract = min(NUM_SETS, available_sets)
    if available_sets < NUM_SETS:
        print(f"Only {available_sets} complete sets are available. Extracting all available sets.")

    # Select a subset of sets
    selected_sets = select_random_sets(all_sets, sets_to_extract)
    print(f"Selected {len(selected_sets)} sets for extraction.")

    # Copy the selected sets to the output directory
    copy_sets(selected_sets, OUTPUT_DIR)
    print("Subset extraction completed successfully.")


if __name__ == "__main__":
    main()
