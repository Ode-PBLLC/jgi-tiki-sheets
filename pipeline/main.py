import cv2
import numpy as np


def correct_perspective(image_path, output_path, min_line_length_ratio=0.5):
    # Read the image
    img = cv2.imread(image_path)
    # Keep a clean copy for final rotation
    clean_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = img.shape[:2]

    # Calculate minimum line length (as a ratio of image dimension)
    min_line_length = min(height, width) * min_line_length_ratio

    # Apply edge detection with adjusted parameters
    edges = cv2.Canny(gray, 30, 150, apertureSize=3)

    # Use probabilistic Hough Transform to get line segments with length information
    line_segments = cv2.HoughLinesP(edges,
                                    rho=1,
                                    theta=np.pi / 180,
                                    threshold=100,
                                    minLineLength=min_line_length,
                                    maxLineGap=50)

    if line_segments is None:
        print("No lines detected. Try adjusting parameters.")
        return 0

    horizontal_angles = []
    vertical_angles = []

    # Process detected line segments
    for line in line_segments:
        x1, y1, x2, y2 = line[0]

        # Calculate line length
        line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        # Only process longer lines
        if line_length >= min_line_length:
            # Calculate angle in degrees
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Normalize angle to 0-180 range
            angle = angle % 180

            # Classify lines as horizontal or vertical
            if angle < 45 or angle > 135:
                horizontal_angles.append(angle if angle < 45 else angle - 180)
            elif 45 <= angle <= 135:
                vertical_angles.append(angle - 90)

    # Calculate rotation angle
    if horizontal_angles:
        rotation_angle = np.median(horizontal_angles)
    elif vertical_angles:
        rotation_angle = np.median(vertical_angles)
    else:
        print("No valid lines detected for rotation calculation")
        return 0

    # Apply a scaling factor to make rotation more aggressive
    rotation_scaling = 1  # Adjust this value to make rotation more or less aggressive
    rotation_angle *= rotation_scaling

    # Create rotation matrix
    center = (width / 2, height / 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)

    # Calculate new image dimensions to prevent cropping
    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    # Adjust translation part of the matrix
    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]

    # Perform rotation on the clean image copy
    rotated_img = cv2.warpAffine(clean_img, rotation_matrix, (new_width, new_height),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))

    # Save the corrected image
    # cv2.imwrite(output_path, rotated_img)

    return rotation_angle

# Example usage
if __name__ == "__main__":
    input_path = ""
    output_path = "corrected_table_new.jpg"
    angle = correct_perspective(input_path, output_path)
    print(f"Image rotated by {angle:.2f} degrees")
