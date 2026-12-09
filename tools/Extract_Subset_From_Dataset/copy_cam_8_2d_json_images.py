import os
import shutil

# Source and destination directories
source_dir = "/data8t_1/anas/CAM_8_SUBSET"
destination_dir = "/data8t_1/anas/CAM_8_SUBSET_CONVERTED"

# Create destination directory if it doesn't exist
os.makedirs(destination_dir, exist_ok=True)

# Get all Camera_8 image files in the source directory
image_files = [f for f in os.listdir(source_dir) if "Camera_8" in f and f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

# Process images and corresponding JSON files
for image_file in sorted(image_files):
    # Source and destination paths for the image
    source_image = os.path.join(source_dir, image_file)
    destination_image = os.path.join(destination_dir, image_file)
    
    # Copy the image
    shutil.copy2(source_image, destination_image)

    # Source and destination paths for the corresponding JSON file
    json_file = os.path.splitext(image_file)[0] + ".json"
    source_json = os.path.join(source_dir, json_file)
    destination_json = os.path.join(destination_dir, json_file)

    # Copy the JSON file if it exists
    if os.path.exists(source_json):
        shutil.copy2(source_json, destination_json)
        print("SUCCESS")
    else:
        print(f"JSON file not found for image: {image_file}")
