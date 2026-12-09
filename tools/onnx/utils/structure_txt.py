import pprint
import os
# --- Main Execution ---
# Ensure these paths are correct for your system
input_file = '/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/epoch_80_no_DCN_torch.txt'
output_file = '/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/tools/onnx/results/epoch_80_no_DCN_test_structural.txt' # Optional: specify an output file

def parse_detection_file(input_filepath):
    """
    Parses the custom detection text file format.

    Args:
        input_filepath (str): Path to the input txt file.

    Returns:
        list: A list of tuples, where each tuple contains:
              (image_path (str), list_of_detection_dicts (list)).
              Returns an empty list if the file cannot be read or is malformed.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found at {input_filepath}")
        return []

    all_results = []
    current_image_path = None
    current_detections = []
    # The 'header_skipped' logic from the original code was removed as it's not
    # applicable to the provided file format where data lines follow IMAGE PATH directly.

    # Define the keys corresponding to the columns in the input file (for dictionary creation)
    keys = ['name', 'truncated', 'occluded', 'alpha', 
            'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 
            'dim_h', 'dim_w', 'dim_l', 
            'loc_x', 'loc_y', 'loc_z', 
            'rotation_y', 'score']

    try:
        with open(input_filepath, 'r') as f:
            line_number = 0
            sample_idx = -1
            for line_content in f:
                line_number += 1
                line = line_content.strip()
                if not line: # Skip empty lines
                    continue

                # Check for structural lines, now accounting for '#' prefix
                if line.startswith('# --- SAMPLE INDEX:'):
                    try:
                        idx = int(line.split(':')[1].split()[0])
                    except (IndexError, ValueError) as e:
                        print(f"Error parsing sample index on line {line_number}: {line}")
                        idx = -1
                    if current_image_path is not None:
                        all_results.append((current_image_path, current_detections))
                    sample_idx = idx
                    current_image_path = None
                    current_detections = []
                    
                elif line.startswith('# IMAGE PATH:'):
                    # If an IMAGE PATH line is encountered, and we were in the middle of processing
                    # another image's detections (e.g., if SAMPLE INDEX was missing), save the old ones.
                    if current_image_path is not None and current_detections: # Check if there's pending data
                         all_results.append((current_image_path, current_detections))
                         # current_detections will be reset for the new path below.

                    path_parts = line.split('# IMAGE PATH: ', 1) # Split robustly
                    if len(path_parts) > 1:
                        current_image_path = path_parts[1].strip()
                        current_detections = [] # Reset detections for this new image path
                    else:
                        print(f"Warning: Malformed IMAGE PATH line {line_number}: '{line_content.strip()}'")
                        current_image_path = None # Invalidate path to prevent parsing subsequent lines as its data
                                     
                # This 'elif' block which checked for 'name truncated occluded' has been removed.
                # Data lines are now handled by the next 'elif current_image_path:' block.
                     
                elif current_image_path:
                    # This block is reached if current_image_path is set, and the line is not
                    # a '# --- SAMPLE INDEX:' or '# IMAGE PATH:' line.
                    # It should be a data line. We also ensure it's not a general comment.
                    if line.startswith('#'): 
                        # This is a comment line (e.g., "# Some other comment") within a sample's data section. Skip it.
                        continue

                    parts = line.split()
                    if len(parts) == len(keys):
                        try:
                            detection = {
                                'name': parts[0],
                                'truncated': float(parts[1]),
                                'occluded': int(parts[2]),
                                'alpha': float(parts[3]),
                                'bbox': [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
                                'dimensions': [float(parts[8]), float(parts[9]), float(parts[10])],
                                'location': [float(parts[11]), float(parts[12]), float(parts[13])],
                                'rotation_y': float(parts[14]),
                                'score': float(parts[15]),
                                'sample_idx': sample_idx,
                            }
                            current_detections.append(detection)
                        except ValueError as e: # Catch specific error for float/int conversion
                             print(f"Warning: Could not parse data values on line {line_number}: '{line_content.strip()}'. Error: {e}")
                        # IndexError is less likely due to len(parts) check but could be added for extreme robustness.
                    else:
                        # This line is not a comment, not a control line, and its part count doesn't match.
                        print(f"Warning: Skipping malformed data line {line_number} for image {current_image_path}: '{line_content.strip()}' (expected {len(keys)} parts, got {len(parts)})")
                # else:
                    # This 'else' block catches lines that appear before the first '# --- SAMPLE INDEX:'
                    # or lines that are not comments and not otherwise handled (e.g. if the file structure is very loose).
                    # if not line.startswith('#'): # If it's not a comment and not processed, it might be an issue.
                    #    print(f"Info: Skipping unrecognized line {line_number}: '{line_content.strip()}' (appears outside of a sample block or is unexpected).")


            # Add the last processed image's results after the loop ends
            if current_image_path is not None:
                all_results.append((current_image_path, current_detections))

    except FileNotFoundError: 
        # This specific exception block might be redundant due to the os.path.exists check,
        # but handles cases where file becomes inaccessible after the check.
        print(f"Error: Input file disappeared or became unreadable during processing: {input_filepath}") 
        return []
    except Exception as e:
        print(f"An unexpected error occurred during parsing: {e}")
        import traceback # Import here for use only in exception
        traceback.print_exc() # Useful for debugging unexpected issues
        return []
        
    return all_results

def format_output(results_data):
    """
    Formats the parsed data into the desired output string format.

    Args:
        results_data (list): The list of tuples returned by parse_detection_file.

    Returns:
        str: The formatted string.
    """
    output_lines = ["=== Combined Detection Results ==="]
    output_lines.append("") # Add a blank line

    for image_path, detections in results_data:
        output_lines.append(f"=== Detections for Image: {image_path} ===")
        output_lines.append(f"  > Final number of detections: {len(detections)}")
        output_lines.append("") # Add a blank line
        output_lines.append("--- Detections ---")
        # Use pprint to format the list of dictionaries nicely
        formatted_detections = pprint.pformat(detections, indent=1, width=80) 
        output_lines.append(formatted_detections)
        output_lines.append("") # Add a blank line after each image's data

    return "\n".join(output_lines)

# 1. Parse the input file
parsed_data = parse_detection_file(input_file)

# 2. Format the data for output
if parsed_data:
    formatted_output = format_output(parsed_data)
    
    # 3. Print to console
    print(formatted_output)
    
    # 4. Optionally, save to a new file
    try:
        with open(output_file, 'w') as f_out:
            f_out.write(formatted_output)
        print(f"\nFormatted output also saved to: {output_file}")
    except Exception as e:
        print(f"\nError saving formatted output to {output_file}: {e}")
else:
    # This message will now only print if the file is truly empty, unreadable, or contains no valid data blocks.
    print("No data was parsed or the input file was empty/malformed.")