import os
import json
import shutil
import numpy as np

# Directory containing the files
base_directory = r"data/BATCH_1_Test-095-20240806-0950"  # Replace with your directory
desire_directory = r"data/kitti"

# Check if the desire_directory is not empty, if so, empty it
if os.listdir(desire_directory):  # Checks if the directory is not empty
    for filename in os.listdir(desire_directory):
        file_path = os.path.join(desire_directory, filename)
        if os.path.isdir(file_path):  # Remove subdirectory
            shutil.rmtree(file_path)
        else:  # Remove file
            os.remove(file_path)

camera_lidar_mapping = {
    "8": "lidar_front",
    "9": "lidar_front4",
    "10": "lidar_front2",
    "11": "lidar_front3"
}
# Function to load bounding boxes from txt files
def save_label(bbox2d_file, bbox3d_file, txt_file):
    bbox_data = {}
    try:
        with open(bbox3d_file, 'r') as f, open(bbox2d_file, 'r') as g:
            data_2d = json.load(g)
            data_3d = json.load(f)
            with open(txt_file, 'w') as t:
                for index, each_2d in enumerate(data_2d['annos']):
                    center = center_calculation(each_2d['coordinate'], each_2d['size'])
                    each_3d = next((item for item in data_3d if item['TrackID'] == each_2d['TrackID']), None)
                    each_3d["coordinate"] = [float(x) for x in each_3d["coordinate"]]
                    each_3d["size"] = [float(x) for x in each_3d["size"]]
                    each_3d["rotation"] = [float(x) for x in each_3d["rotation"]]
                    kitti_line = (
                        f"{each_3d['category'].split('.')[0]} "
                        f"{each_2d['Truncation']} "
                        f"{each_2d['Occlusion']} "
                        f"{calculate_alpha(each_3d['rotation'][1], each_3d['coordinate'][0], each_3d['coordinate'][2])} "#Observation Angle of object 
                        f"{each_2d['coordinate'][0]} {each_2d['coordinate'][1]} "
                        f"{each_2d['coordinate'][0]+each_2d['size'][0]} {each_2d['coordinate'][1]+each_2d['size'][1]} "
                        f"{each_3d['size'][1]} {each_3d['size'][2]} {each_3d['size'][0]} "#h,w,l
                        f"{each_3d['coordinate'][0]} {each_3d['coordinate'][1]} {each_3d['coordinate'][2]} "
                        f"{each_3d['rotation'][1]} "
                        f"{center[0]} {center[1]}\n"
                    )
                    t.write(kitti_line)
    except Exception as e:
        print(f"Error reading bounding box file {bbox2d_file}: {e}")

    return bbox_data


def center_calculation(coordinate, size):
    center = [coordinate[0] + size[0] / 2, coordinate[1] + size[1] / 2]
    return center


def calculate_alpha(yaw, x, z):
    """
    Calculate the alpha (observation angle) based on yaw and the object's position (x, z).

    Parameters:
        yaw (float): The yaw angle of the object in radians.
        x (float): The x-coordinate of the object's position in the camera coordinate system.
        z (float): The z-coordinate of the object's position in the camera coordinate system.

    Returns:
        float: The calculated alpha angle in radians.
    """
    alpha = yaw - np.arctan2(x, z)
    # Normalize alpha to be within [-pi, pi]
    alpha = np.arctan2(np.sin(alpha), np.cos(alpha))
    return alpha

# Loop through files in the directory and process each set
files = os.listdir(base_directory)

# Sort the files into groups based on their prefixes (e.g., '1_', '2_')
file_groups = {}
for file in files:
    prefix = file.split('.')[0] + '.' + file.split('.')[1]
    for cam_id in camera_lidar_mapping:
        cam_prefix = prefix + '.Camera_' + cam_id + '.'
        lidar_prefix = prefix + '.innovusion_' + camera_lidar_mapping[cam_id] + '.'
        if cam_prefix not in file_groups:
            file_groups[cam_prefix] = []
        if cam_prefix in file or lidar_prefix in file:
            file_groups[cam_prefix].append(file)

# Now loop through the file groups and process the corresponding files

for prefix, file_list in file_groups.items():
    bbox2d_file = None
    bbox3d_file = None
    image_file = None

    for file in file_list:
        # Identify the 2D bounding box file by looking for 'image' in the name
        if file.startswith(f"{prefix}") and file.endswith('.json'):
            bbox2d_file = os.path.join(base_directory, file)
        # Identify the 3D bounding box file by checking it starts with the prefix and does not contain 'image'
        elif 'lidar' in file and file.endswith('.json'):
            bbox3d_file = os.path.join(base_directory, file)
        # Check for image file extensions
        elif file.endswith('.png') or file.endswith('.jpg') or file.endswith('.jpeg'):
            dest_image_path = os.path.join(desire_directory, 'images', file)
            base_image_path = os.path.join(base_directory, file)
            txt = file.split('.jpg')[0] + '.txt'
            txt_file = os.path.join(desire_directory, 'labels', txt)
            if not os.path.exists(os.path.join(desire_directory, 'images')):
                os.makedirs(os.path.join(desire_directory, 'images'))
            if not os.path.exists(os.path.join(desire_directory, 'labels')):
                os.makedirs(os.path.join(desire_directory, 'labels'))

    # Debugging - check if the files are correctly identified
    print(f"Image file: {base_image_path}")

    if not (bbox2d_file and bbox3d_file and base_image_path):
        print(f"Skipping {prefix} due to missing files.")
        continue


    shutil.copy(base_image_path, dest_image_path)
    # Load the 2D and 3D bounding box data
    save_label(bbox2d_file, bbox3d_file, txt_file)


    print(f"New txt file saved as {base_image_path}")
# Define directory and file paths
image_sets_dir = os.path.join(desire_directory, 'ImageSets')
train_txt_file = os.path.join(image_sets_dir, 'train.txt')
val_txt_file = os.path.join(image_sets_dir, 'val.txt')

# Create 'ImageSets' directory if it doesn't exist
if not os.path.exists(image_sets_dir):
    os.makedirs(image_sets_dir)

# Assuming 'files' is a list of image files, for example:
images = [f for f in os.listdir(os.path.join(desire_directory, 'images'))]

# Open the text files in append mode ('a') to add new entries
with open(train_txt_file, 'a') as train_file, open(val_txt_file, 'a') as val_file:
    for file in images:
        # Assuming you're using the file name directly
        image_name = file.split('\\')[-1]
        train_file.write(f"{image_name}\n")
        val_file.write(f"{image_name}\n")
        # Decide the condition to separate train and validation (for example, 80-20 split)
        # Example: You could decide based on the index or randomly assign them
        # if some_condition_for_train(file):
        #     train_file.write(f"{image_name}\n")
        # else:
        #     val_file.write(f"{image_name}\n")

