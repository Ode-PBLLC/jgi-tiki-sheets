import base64

import cv2
import numpy as np
import re
from openai import OpenAI
from PIL import Image

from ExperimentSheet import Sheet, Cell
import PROMPTS
from Keys import ProviderKeys
from env_vars import *
import io
import json
import os
import pickle
import yaml
from datetime import datetime, timedelta
from math import atan2, degrees


class CellAnalysis:

    def __init__(self, image: cv2.typing.MatLike):
        self.image = image

    def _extract_color_information(self, cell: np.ndarray):
        """
        Extracts the mean and standard deviation of the color channels in RGB space.

        Args:
            cell (np.ndarray): The cell image in BGR format.

        Returns:
            tuple: (mean_color, std_color), where each is a tuple of RGB channel values.
        """
        if cell is None or cell.size == 0:
            raise ValueError("The input cell is empty or invalid.")

        h, w = cell.shape[:2]
        x_start = int(w * core_cell_length_cutoff_ratio)
        x_end = int(w * (1 - core_cell_length_cutoff_ratio))
        y_start = int(h * core_cell_length_cutoff_ratio)
        y_end = int(h * (1 - core_cell_length_cutoff_ratio))

        # Extract the center region
        center_cell = cell[y_start:y_end, x_start:x_end]

        # Convert the center region to RGB
        cell_rgb = cv2.cvtColor(center_cell, cv2.COLOR_BGR2RGB)

        # Calculate the mean color of the cell
        mean_color = tuple(np.mean(cell_rgb, axis=(0, 1)))

        # Calculate the standard deviation of the color channels
        std_color = tuple(np.std(cell_rgb, axis=(0, 1)))

        return {
            "mean_color":mean_color,
            "std_color":std_color
        }
    
    def _detect_markers(self, cell: np.ndarray, cell_label = None):
        """
        Completely follows connected component analysis only. Other methods are too difficult to work with to understand the cell shapes.
        """
        cell_rgb = cell.copy()

        height, width = cell.shape[:2]

        img = cv2.cvtColor(cell_rgb, cv2.COLOR_BGR2GRAY) 

        cell_gray = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                                cv2.THRESH_BINARY, 19, 30)      # Removes Highlighted region if any


        dot_detected = False
        slash_detected = False
        hline_detected = False
        vert_percent = 0

        height, width = cell_gray.shape
        scale_factor = SCALE_FACTOR # Make the regions big so that we need not deal with decimal pixels.
        display_img = cv2.resize(cell_gray, (width * scale_factor, height * scale_factor), 
                        interpolation=cv2.INTER_NEAREST) # Approximation is necessary to better deal with irregular shapes

        display_img = cv2.bitwise_not(display_img)  # Reverse the colors.

        display_img[:, :20] = 0  # Left column
        display_img[:, -20:] = 0  # Right column

        display_img2 = display_img.copy()

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(display_img, connectivity=8)

        # Make a copy of original image for visualization (convert to BGR if grayscale)
        if len(display_img.shape) == 2:
            display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
    
        # Skip label 0 as it's the background
        for label in range(1, num_labels):
            # Get the bounding box for this component
            x = stats[label, cv2.CC_STAT_LEFT]
            y = stats[label, cv2.CC_STAT_TOP]
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]
            actual_area = stats[label, cv2.CC_STAT_AREA]

            component_points = np.where(labels == label)
            y_coords = component_points[0]
            x_coords = component_points[1]

            median_x = np.median(x_coords)
            median_y = np.median(y_coords)

            # Calculate percentages for this connected component
            width_percent = (w / width) * 100 / scale_factor 
            height_percent = (h / height) * 100 / scale_factor
            
            # Draw rectangle for this component
            cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green rectangle
            
            # Add label number
            cv2.putText(display_img, f"Label:{label}", (x+20, y+20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            # Check for a slash
            if SLASH_WIDTH_LOWER_LIMIT < width_percent <= SLASH_WIDTH_UPPER_LIMIT and\
                    SLASH_HEIGHT_LOWER_LIMIT < height_percent <= SLASH_HEIGHT_UPPER_LIMIT and not slash_detected:

                if w * h > AREA_MULTIPLIER_FOR_BBOX * actual_area:

                    coeffs = np.polyfit(x_coords, y_coords, 1)
                    angle = abs(degrees(atan2(coeffs[0], 1)))

                    centroid_x = centroids[label][0]
                    centroid_y = centroids[label][1]

                    is_slash = (
                        SLASH_AREA_PERCENT_LOWER_LIMIT < (actual_area/(w*h)) < SLASH_AREA_PERCENT_UPPER_LIMIT and  # Not too sparse, not too dense
                        SLASH_ANGLE_LOWER_LIMIT <= angle <= SLASH_ANGLE_UPPER_LIMIT  and # Appropriate angle
                        SLASH_CENTROID_DISTANCE_LOWER_LIMIT * (width * scale_factor) < centroid_x < SLASH_CENTROID_DISTANCE_UPPER_LIMIT * (width * scale_factor) and
                        SLASH_CENTROID_DISTANCE_LOWER_LIMIT * (height * scale_factor) < centroid_y < SLASH_CENTROID_DISTANCE_UPPER_LIMIT * (height * scale_factor) and # The centroid of the bounding box should be at the center
                        SLASH_MEDIAN_DISTANCE_LOWER_LIMIT * (width * scale_factor) < median_x < SLASH_MEDIAN_DISTANCE_UPPER_LIMIT * (width * scale_factor) and
                        SLASH_MEDIAN_DISTANCE_LOWER_LIMIT * (height * scale_factor) < median_y < SLASH_MEDIAN_DISTANCE_UPPER_LIMIT * (height * scale_factor) # The median of the points should not be at the edges.
                    )

                    slash_detected = is_slash

            # Check for a dot
            if 17 < width_percent < 50 and 17 < height_percent < 50 and not dot_detected:
                # Check if the component is a dot

                is_dot = (
                        actual_area > ACTUAL_AREA_PIXEL_COUNT_THRESHOLD and  # Not too small (ignore the TZ artifact)
                        DOT_AREA_PERCENT_LOWER_LIMIT < (actual_area / (w * h)) < DOT_AREA_PERCENT_UPPER_LIMIT and  # Not too sparse, not too dense
                        DOT_MEDIAN_DISTANCE_LOWER_LIMIT * (width * scale_factor) < median_x < DOT_MEDIAN_DISTANCE_UPPER_LIMIT * (width * scale_factor) and
                        DOT_MEDIAN_DISTANCE_LOWER_LIMIT * (height * scale_factor) < median_y < DOT_MEDIAN_DISTANCE_UPPER_LIMIT * (height * scale_factor)
                # It should be in the center region
                )

                if is_dot and not slash_detected:
                    dot_detected = True

            # Check for a horizontal line
            if HLINE_WIDTH_PERCENT_LOWER_LIMIT <= width_percent <= HLINE_WIDTH_PERCENT_UPPER_LIMIT and\
                    HLINE_HEIGHT_PERCENT_LOWER_LIMIT < height_percent <= HLINE_HEIGHT_PERCENT_UPPER_LIMIT and not hline_detected:

                # NOTE: This functionality can be improved with MorphologyEx() with (1,n) kernel to detect horizontal lines.
                coeffs = np.polyfit(x_coords, y_coords, 1)
                angle = abs(degrees(atan2(coeffs[0], 1)))

                is_hline = (
                    HLINE_AREA_PERCENT_LOWER_LIMIT < (actual_area/(w*h)) <= HLINE_AREA_PERCENT_UPPER_LIMIT and  # Not too sparse, not too dense
                    ((HLINE_ANGLE_LOWER_LIMIT <= angle <= HLINE_ANGLE_UPPER_LIMIT) or (angle >= HLINE_REVERSE_ANGLE_LOWER_LIMIT)) # Appropriate angle
                )

                hline_detected = is_hline

                if hline_detected:
                    vert_percent = (y + h/2) / (height * scale_factor) * 100
            

        return {
            "dot_detected": dot_detected,
            "slash_detected": slash_detected,
            "horizontal_line_detected": hline_detected,
            "position_hline": vert_percent # The percentage of the horizontal line from the top of the cell
        }

    def _analyze_cell(self, cell: np.ndarray, cell_label:str):

        color_information = self._extract_color_information(cell)
        marker_information = self._detect_markers(cell, cell_label)

        return {
            "color_information": color_information,
            "marker_information": marker_information
        }

    def read_cell(self, coordinates_list: list, just_image=False, cell_label: str =None):
        """
        Extract the cell from the image using the provided coordinates and pass it
        as a numpy array to other functions.

        Args:
            coordinates_list (list): List of coordinates defining the cell boundary.
                Format: [[[x1, y1]], [[x2, y2]], ...]

        Returns:
            dict: Analysis result containing color information and marker detection.
        """
        # Create a mask for the region defined by coordinates_list
        mask = np.zeros_like(self.image[:, :, 0], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(coordinates_list, dtype=np.int32)], 255)

        # Extract the region of interest using bitwise_and
        extracted_cell = cv2.bitwise_and(self.image, self.image, mask=mask)

        # Crop the bounding rectangle of the cell
        x, y, w, h = cv2.boundingRect(np.array(coordinates_list, dtype=np.int32))
        cell = extracted_cell[y:y + h, x:x + w]

        if just_image:
            return cell

        return_val = self._analyze_cell(cell, cell_label)
        return_val.update({"cell": cell})
        # Analyze the extracted cell
        return return_val


class Transliteration:

    def __init__(self, image: cv2.typing.MatLike):
        self.image = image
        self.min_line_length_ratio = MIN_LINE_LENGTH_RATIO
        self.mask = cv2.imread("pipeline/table_structure/skeletonized_lines.png", cv2.IMREAD_GRAYSCALE)

        img = self.image
        # Keep a clean copy for final rotation
        clean_img = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        height, width = img.shape[:2]

        # Calculate minimum line length (as a ratio of image dimension)
        min_line_length = min(height, width) * self.min_line_length_ratio

        # Apply edge detection with adjusted parameters
        edges = cv2.Canny(gray, CANNY_EDGE_THRESHOLD1, CANNY_EDGE_THRESHOLD2, apertureSize=3)

        # Use probabilistic Hough Transform to get line segments with length information
        line_segments = cv2.HoughLinesP(edges,
                                        rho=1,
                                        theta=np.pi / 180,
                                        threshold=100,
                                        minLineLength=min_line_length,
                                        maxLineGap=50)

        if line_segments is None:
            #print("No lines detected. Try adjusting parameters.")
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
            #print("No valid lines detected for rotation calculation")
            return 0

        # Apply a scaling factor to make rotation more aggressive
        rotation_scaling = ROTATION_SCALING_FACTOR  # Adjust this value to make rotation more or less aggressive
        rotation_angle *= rotation_scaling

        print("Rotation angle: {:.2f}".format(rotation_angle))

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

        self.image = rotated_img

    def get_base_mask(self):

        return self.mask

    def identify_table_structure(self):

        # Step 1: Preprocess the Image
        def preprocess_image(img):

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Improve contrast using CLAHE
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            contrast_img = clahe.apply(gray)

            # Thresholding (Adaptive)
            thresh = cv2.adaptiveThreshold(contrast_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, 15, 10)

            # Noise removal (Morphological closing)
            kernel = np.ones((3, 3), np.uint8)
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

            return img, cleaned

        # Step 2: Detect Vertical and Horizontal Lines
        def detect_lines(binary_img):
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))

            # Detect horizontal and vertical lines
            horizontal_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
            vertical_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

            # Combine horizontal and vertical lines
            table_lines = cv2.add(horizontal_lines, vertical_lines)
            return table_lines


        # Step 3: Execute the Pipeline
        img, cleaned = preprocess_image(self.image)  # Preprocess the image
        table_lines = detect_lines(cleaned)  # Detect table lines

        return table_lines


    def find_translation_values(self):

        mask1 = self.get_base_mask()
        mask2 = self.identify_table_structure()

        # Binarize masks (ensure binary format 0 and 255)
        _, mask1 = cv2.threshold(mask1, 127, 255, cv2.THRESH_BINARY)
        _, mask2 = cv2.threshold(mask2, 127, 255, cv2.THRESH_BINARY)

        # Pad smaller image to match the larger one
        def pad_images_to_same_size(img1, img2):
            h1, w1 = img1.shape
            h2, w2 = img2.shape

            # Determine new dimensions
            new_height = max(h1, h2)
            #print("Additional padding to height is ", abs(h1 - h2))
            new_width = max(w1, w2)
            #print("Additional padding to width is ", abs(w1 - w2))

            # Create new images with black padding
            padded_img1 = np.zeros((new_height, new_width), dtype=np.uint8)
            padded_img2 = np.zeros((new_height, new_width), dtype=np.uint8)

            # Place original images in the top-left corner of the padded images.
            # NOTE: BECAUSE OF THE WAY THE IMAGES ARE PADDED, THE TRANSLATION VALUES WILL REMAIN UNCHANGED.
            padded_img1[:h1, :w1] = img1
            padded_img2[:h2, :w2] = img2

            return padded_img1, padded_img2

        # Pad the masks
        mask1, mask2 = pad_images_to_same_size(mask1, mask2)

        # Define a function to calculate overlap using bitwise AND
        def calculate_overlap(img1, img2):
            overlap = cv2.bitwise_and(img1, img2)
            return np.sum(overlap == 255)

        # Function to calculate the alignment error
        def calculate_horizontal_alignment_error(mask1, mask2):

            left1_points = []
            left2_points = []

            right1_points = []
            right2_points = []

            for y in range(mask1.shape[0]):
                x_vals_mask1 = np.where(mask1[y, :] == 255)[0]
                x_vals_mask2 = np.where(mask2[y, :] == 255)[0]
                if len(x_vals_mask1) > 0:
                    left1_points.append((x_vals_mask1[0], y))
                    right1_points.append((x_vals_mask1[-1], y))
                if len(x_vals_mask2) > 0:
                    left2_points.append((x_vals_mask2[0], y))
                    right2_points.append((x_vals_mask2[-1], y))

            # Match points based on y-values
            left1_dict = {y: x for x, y in left1_points}
            left2_dict = {y: x for x, y in left2_points}

            common_y = set(left1_dict.keys()).intersection(left2_dict.keys())
            distances_left = [abs(left2_dict[y] - left1_dict[y]) for y in common_y]

            right1_dict = {y: x for x, y in right1_points}
            right2_dict = {y: x for x, y in right2_points}

            common_y = set(right1_dict.keys()).intersection(right2_dict.keys())
            distances_right = [abs(right2_dict[y] - right1_dict[y]) for y in common_y]

            # Return the median distance as error
            if distances_left and distances_right:
                return np.median(distances_left) + np.median(distances_right)
            else:
                return float('inf')  # No alignment possible

        def calculate_vertical_alignment_error(mask1, mask2):

            top1_points = []
            top2_points = []

            bottom1_points = []
            bottom2_points = []

            for x in range(mask1.shape[1]):
                y_vals_mask1 = np.where(mask1[:, x] == 255)[0]
                y_vals_mask2 = np.where(mask2[:, x] == 255)[0]
                if len(y_vals_mask1) > 0:
                    top1_points.append((x, y_vals_mask1[0]))
                    bottom1_points.append((x, y_vals_mask1[-1]))
                if len(y_vals_mask2) > 0:
                    top2_points.append((x, y_vals_mask2[0]))
                    bottom2_points.append((x, y_vals_mask2[-1]))

            # Match points based on y-values
            top1_dict = {x: y for x, y in top1_points}
            top2_dict = {x: y for x, y in top2_points}

            common_x = set(top1_dict.keys()).intersection(top2_dict.keys())
            distances_top = [abs(top2_dict[x] - top1_dict[x]) for x in common_x]

            right1_dict = {x: y for x, y in bottom1_points}
            right2_dict = {x: y for x, y in bottom2_points}

            common_x = set(right1_dict.keys()).intersection(right2_dict.keys())
            distances_bottom = [abs(right2_dict[x] - right1_dict[x]) for x in common_x]

            # Return the median distance as error
            if distances_top and distances_bottom:
                return np.median(distances_top) + np.median(distances_bottom)
            else:
                return float('inf')  # No alignment possible

        # Translate mask1 over mask2
        height, width = mask1.shape
        max_overlaps = []

        # Define translation range (e.g., -50 to 50 pixels in both directions)
        x_translation_range = range(-50, 51)
        y_translation_range = range(-10,11)

        for dx in x_translation_range:
            for dy in y_translation_range:
                # Translate mask1
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                translated_mask1 = cv2.warpAffine(mask1, M, (width, height), borderValue=0)

                # Calculate overlap
                overlap = calculate_overlap(translated_mask1, mask2)
                max_overlaps.append(((dx, dy), overlap))

        # Sort by overlap values in descending order
        max_overlaps = sorted(max_overlaps, key=lambda x: x[1], reverse=True)

        # Get top N positions
        N = 15  # Number of top positions to consider
        top_positions = max_overlaps[:N]

        # Evaluate positions based on alignment error
        min_error = float('inf')
        final_best_position = top_positions[0][0]

        for position, _ in top_positions:
            dx, dy = position
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            translated_mask1 = cv2.warpAffine(mask1, M, (width, height), borderValue=0)

            # Compute alignment error
            error = calculate_horizontal_alignment_error(translated_mask1, mask2) + calculate_vertical_alignment_error(
                translated_mask1, mask2)

            if error < min_error:
                min_error = error
                final_best_position = position

        return final_best_position


    def get_cell_coordinates(self):

        labeled_polygons = None

        if os.path.exists("pipeline/table_structure/merged_mask_coordinates.pkl"):

            with open("pipeline/table_structure/merged_mask_coordinates.pkl", 'rb') as f:
                labeled_polygons = pickle.load(f)
        
        else:

            def preprocess_image(image):

                image = cv2.cvtColor(image, cv2.IMREAD_COLOR)

                # Convert to grayscale
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                # Apply binary thresholding to better detect lines
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

                # Invert the image for better contour detection
                thresh = cv2.bitwise_not(thresh)
                return image, thresh

            def remove_duplicate_points(polygon):
                points = [tuple(pt[0]) for pt in polygon]  # Convert to a list of tuples
                unique_points = list(dict.fromkeys(points))  # Preserve order and remove duplicates
                return np.array(unique_points, dtype=np.int32).reshape(-1, 1, 2)  # Convert back to Nx1x2

            def reorder_points_clockwise(polygon):
                # Convert points to a simple 2D array
                points = np.array([pt[0] for pt in polygon])

                # Calculate centroid to sort around
                centroid = np.mean(points, axis=0)

                # Sort points by angle with respect to centroid
                angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
                sorted_indices = np.argsort(angles)
                ordered_points = points[sorted_indices]

                # Reshape back to original Nx1x2 format
                return np.array(ordered_points, dtype=np.int32).reshape(-1, 1, 2)

            def detect_and_complete_polygons(thresh):
                # Detect edges
                edges = cv2.Canny(thresh, 0, 50)

                # Find contours with hierarchy to detect nested cells
                contours, hierarchy = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

                polygons = []
                for i, cnt in enumerate(contours):
                    # Use hierarchy to ensure only outermost and nested contours
                    if hierarchy[0][i][3] == -1:  # Outermost contour
                        # Approximate the contour to a polygon
                        epsilon = 0.01 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)

                        if not cv2.isContourConvex(approx):
                            x, y, w, h = cv2.boundingRect(cnt)
                            if w > 300 or h > 300:
                                continue  # Skip Large non-convex polygons

                        if cv2.contourArea(approx) == 1:
                            continue

                        if len(approx) >= 4:  # Only consider shapes with at least 4 vertices
                            # Check edge alignment (horizontal and vertical constraints)
                            aligned_edges = []
                            for j in range(len(approx)):
                                x1, y1 = approx[j][0]
                                x2, y2 = approx[(j + 1) % len(approx)][0]
                                dx, dy = abs(x2 - x1), abs(y2 - y1)

                                # Calculate the angle of the edge
                                if dx == 0:
                                    angle = 90  # Vertical line
                                else:
                                    angle = np.degrees(np.arctan(dy / dx))

                                # Check for horizontal or vertical edges
                                if (angle > 355) or (angle <= 5) or (85 <= angle <= 95):
                                    aligned_edges.append((x1, y1, x2, y2))

                            # Keep the polygon if most edges are aligned
                            if len(aligned_edges) >= len(approx) * 0:
                                polygons.append(approx)

                return polygons

            def assign_row_col_labels(polygons):
                # Sort polygons by their horizontal position (left to right) based on centroid x
                polygons.sort(key=lambda poly: cv2.boundingRect(poly)[0] + cv2.boundingRect(poly)[2] // 2)

                labeled_polygons = {}
                columns = []  # List of columns to hold polygons with similar horizontal alignment
                col_index = 1

                for poly in polygons:
                    poly = remove_duplicate_points(poly)
                    poly = reorder_points_clockwise(poly)
                    # Calculate the centroid of the polygon
                    x, y, w, h = cv2.boundingRect(poly)
                    centroid_x = x + w // 2
                    centroid_y = y + h // 2
                    area = cv2.contourArea(poly)
                    added_to_column = False

                    # Check if the polygon fits into an existing column (based on horizontal proximity)
                    for column in columns:
                        if abs(centroid_x - column['x_median']) < 10:  # Horizontal proximity check
                            column['polygons'].append((centroid_y, poly, area))
                            column['x_coords'].append(centroid_x)
                            column['x_median'] = np.median(column['x_coords'])  # Update x median
                            added_to_column = True
                            break

                    if not added_to_column:
                        # Create a new column if horizontal proximity check fails
                        columns.append({
                            'x_median': centroid_x,
                            'x_coords': [centroid_x],
                            'polygons': [(centroid_y, poly, area)]
                        })

                # Assign column and row labels
                for column in columns:
                    # Sort polygons in the column by their vertical centroid
                    column['polygons'].sort(key=lambda p: p[0])
                    row_index = 1
                    row_coords = []  # To track vertical centroids for rows

                    for centroid_y, poly, area in column['polygons']:
                        # Check if the polygon fits into an existing row
                        if row_coords and abs(centroid_y - row_coords[-1]) < 10:
                            # Same row, do not increment row index
                            pass
                        else:
                            # New row
                            row_coords.append(centroid_y)

                        labeled_polygons[f"r{row_index},c{col_index}"] = (poly, area)
                        row_index += 1

                    col_index += 1

                return labeled_polygons

            image, thresh = preprocess_image(self.get_base_mask())

            # Detect and complete polygons
            polygons = detect_and_complete_polygons(thresh)

            # Remove duplicate points and reorder vertices
            polygons = [reorder_points_clockwise(remove_duplicate_points(poly)) for poly in polygons]

            # Assign column and row labels
            labeled_polygons = assign_row_col_labels(polygons)
            original_labeled_polygons = labeled_polygons.copy()

            with open("pipeline/table_structure/merged_mask_coordinates.pkl", "wb") as f:
                pickle.dump(original_labeled_polygons, f)

        # Translate the polygons to the original image space
        translation_coords = self.find_translation_values()
        print(translation_coords)
        dx, dy = translation_coords

        for key, value in labeled_polygons.items():
            poly, area = value
            # Translate the polygon vertices to the original image space
            translated_poly = poly.copy()
            translated_poly[:, :, 0] += dx
            translated_poly[:, :, 1] += dy

            labeled_polygons[key] = (translated_poly, area)
        
        def draw_labeled_polygons(image, labeled_polygons):
            # Draw the labeled polygons on the image
            for label, (poly,area) in labeled_polygons.items():
                cv2.polylines(image, [poly], isClosed=True, color=(0, 255, 0), thickness=1)
                x, y, _, _ = cv2.boundingRect(poly)
                if 'c0' in label:
                    cv2.putText(image, label, (x + 5, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            return image
        
        # Draw labeled polygons on the original image
        annotated_image = draw_labeled_polygons(self.image.copy(), labeled_polygons)

        # Save or display the results
        #cv2.imwrite("pipeline/annotated_image.png", annotated_image)

        return labeled_polygons

    def get_metadata_from_llm(self):

        # Use OpenAI API to transliterate the text
        client = OpenAI(api_key=ProviderKeys.fetch_key("openai",api)["api_key"])

        def get_base64_image(image):
            # Convert BGR (OpenCV default) to RGB
            rgb_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)

            # Convert to PIL Image
            pil_img = Image.fromarray(rgb_image)

            # Save image to an in-memory buffer
            buffer = io.BytesIO()
            pil_img.save(buffer, format="png")

            # Get bytes and encode as Base64
            base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

            return base64_str

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                  "role": "system",
                  "content": PROMPTS.METADATA_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please find out all the metadata information from the given image."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{get_base64_image(cv2.cvtColor(cv2.imread('pipeline/table_structure/example.jpg'), cv2.COLOR_BGR2RGB))}",
                                "detail": "high"
                            }
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": """
                    ```
                    {
                        "target": "SAM(0)",
                        "tarehe": "01-01-2016",
                        "b_rekordi": "Ashahadu",
                        "ramani": "Ashahadu",
                        "gps_namba": "A2"
                    }
                    ```
                    """
                },
                  {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please find out all the metadata information from the given image."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{get_base64_image(cv2.cvtColor(cv2.imread('pipeline/table_structure/example2.jpg'), cv2.COLOR_BGR2RGB))}",
                                "detail": "high"
                            }
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": """
                    ```
                    {
                        "target": "FU",
                        "tarehe": "05-01-2016",
                        "b_rekordi": "SAMSON",
                        "ramani": "SAMSON",
                        "gps_namba": "2"
                    }
                    ```
                    """
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please find out all the metadata information from the given image."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{get_base64_image(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))}",
                                "detail": "high"
                            }
                        }
                    ],
                }
            ],
            max_tokens=4000,
            stream=False
        )

        return_val = response.choices[0].message.content

        pattern = re.compile(r"\{[\s\S]*?\}")
        match = pattern.search(return_val)
        if match:
            return json.loads(match.group(0))
        else:
            return None

    def get_string_from_llm(self, cell_image:np.ndarray):

        client = OpenAI(api_key=ProviderKeys.fetch_key("openai",api)["api_key"])

        #Image.fromarray(cell_image).save("cell_image.png")

        def get_base64_image(image):
            # Convert the image to base64 format
            pil_image = Image.fromarray(image)
            buffer = io.BytesIO()
            pil_image.save(buffer, format="PNG")
            base64_str = base64.b64encode(buffer.getvalue()).decode()
            return base64_str

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": PROMPTS.CHAKULA_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What is the text that is present in the given image?"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{get_base64_image(cell_image)}"
                            }
                        }
                    ],
                }
            ],
            max_tokens=1000,
            stream=False
        )

        return_val = response.choices[0].message.content

        pattern = re.compile(r"\{[\s\S]*?\}")
        match = pattern.search(return_val)
        if match:
            return json.loads(match.group(0))
        else:
            return None



    def build_table_structure(self): # This function can be built for overall table reconstruction.

        metadata_info = self.get_metadata_from_llm()

        if metadata_info is None:
            raise ValueError("Metadata information not found.")

        sheet = Sheet(**metadata_info)

        print(metadata_info)

        # Get the cell coordinates
        # cell_coordinates = self.get_cell_coordinates()
        # cell_indices = np.array(list(cell_coordinates.keys()))
        # food_indices = cell_indices[np.char.find(cell_indices, 'c18') != -1]

        # cell_analysis = CellAnalysis(self.image)

        # for index in food_indices:
        #     match = re.match(r"r(\d+),c(\d+)", index)
        #     row, col = int(match.group(1)), int(match.group(2))

        #     if row < 4:
        #         continue

        #     #print(f"Processing cell {index} out of total columns {len(index)}")
        #     return_val = cell_analysis.read_cell(cell_coordinates[index][0])
        #     color_info = return_val['color_information']
        #     std_values = color_info[1]
        #     mean_values = color_info[0]
        #     #print(mean_values, std_values)
        #     if std_values[0] > 40 or std_values[1] > 40 or std_values[2] > 40: 
        #         #print(f"{index} : ",self.get_string_from_llm(return_val["cell"]))
        #         food = self.get_string_from_llm(return_val["cell"])
        #         print("-"*100)
        #         print(f"FB_FOL_date: {sheet.date}\n"+ f"FB_FOL_B_focal_AnimID: {sheet.target}\n" + f"FB_FPL_local_food_part: {food['category']}\n" + f"FB_FL_local_food_name: {','.join(food['fruit'])}")
        #         print("-"*100)
        #         # sheet.core_table.append(Cell(row=row,column=col,cell_type="Food", cell = cell_coordinates[index][0]))
                    
    

    def describe_table(self, sheet = None):

        cell_coordinates = self.get_cell_coordinates()

        cell_analysis = CellAnalysis(self.image)

        if not sheet:
            sheet = Sheet()

        cells_list = []

        for key, value in cell_coordinates.items():
            
            match = re.match(r"r(\d+),c(\d+)", key)
            row, col = int(match.group(1)), int(match.group(2))

            return_val = cell_analysis.read_cell(value[0], cell_label=f"{row},{col}")

            if col == 18:
                cell = Cell(row=row, column=col, cell_type="Food", cell_coordinates = value[0], value=return_val)
            elif col == 54:
                cell = Cell(row=row, column=col, cell_type="WW", cell_coordinates = value[0], value=return_val)
            elif col == 55:
                cell = Cell(row=row, column=col, cell_type="WAT", cell_coordinates = value[0], value=return_val)
            elif col == 56:
                cell = Cell(row=row, column=col, cell_type="WAG", cell_coordinates = value[0], value=return_val)
            elif col == 57:
                cell = Cell(row=row, column=col, cell_type="MV", cell_coordinates = value[0], value=return_val)
            elif col == 58:
                cell = Cell(row=row, column=col, cell_type="RA", cell_coordinates = value[0], value=return_val)
            else:
                cell = Cell(row=row, column=col, cell_type="Regular", cell_coordinates = value[0], value=return_val)

            cells_list.append(cell)

            sheet.core_table = cells_list

        return sheet


if __name__ == '__main__':
    image = cv2.imread("pipeline/data/B-Rec T&Gs KK, 2016, January_page_5.png")
    transliteration = Transliteration(image)
    # matrix = transliteration.get_cell_coordinates()
    # print(matrix)
    transliteration.build_table_structure()
    # roi_cells = transliteration.describe_table()
    # print(roi_cells.core_table)


    # def parse_time(time_str):
    #     """Convert time string to datetime object."""
    #     return datetime.strptime(time_str, '%H:%M')
    #
    #
    # def format_time(dt):
    #     """Convert datetime object back to time string."""
    #     return dt.strftime('%H:%M')
    #
    #
    # def find_regions(time_slots):
    #     """
    #     Group consecutive 15-minute time slots into regions.
    #     Input: List of tuples (code, time)
    #     Output: List of tuples (code, start_time, end_time)
    #     """
    #     if not time_slots:
    #         return []
    #
    #     # Sort time slots by code and time
    #     sorted_slots = sorted(time_slots, key=lambda x: (x[0], parse_time(x[1])))
    #
    #     regions = []
    #     current_code = None
    #     start_time = None
    #     prev_time = None
    #
    #     for code, time in sorted_slots:
    #         current_time = parse_time(time)
    #
    #         # Start new region if:
    #         # 1. First entry
    #         # 2. Different code
    #         # 3. Time gap > 15 minutes
    #         if (current_code is None or
    #                 code != current_code or
    #                 (prev_time and (current_time - prev_time) > timedelta(minutes=15))):
    #
    #             # Save previous region if exists
    #             if current_code is not None and start_time is not None:
    #                 regions.append((
    #                     current_code,
    #                     format_time(start_time),
    #                     format_time(prev_time + timedelta(minutes=15))
    #                 ))
    #
    #             # Start new region
    #             current_code = code
    #             start_time = current_time
    #
    #         prev_time = current_time
    #
    #     # Add final region
    #     if current_code is not None and start_time is not None:
    #         regions.append((
    #             current_code,
    #             format_time(start_time),
    #             format_time(prev_time + timedelta(minutes=15))
    #         ))
    #
    #     return regions
    #
    #
    # def process_data(data):
    #     """Process the input data and return regions for each category."""
    #     results = {}
    #
    #     # Process highlighted, dot, and slash categories
    #     for category in ['highlighted', 'dot', 'slash']:
    #         if category in data:
    #             results[category] = find_regions(data[category])
    #
    #     # Include horizontal_line data as is
    #     if 'horizontal_line' in data:
    #         results['horizontal_line'] = data['horizontal_line']
    #
    #     return results
    #
    #
    # result = process_data(roi_cells)
    # for category, regions in result.items():
    #     if category != 'horizontal_line':
    #         print(f"\n{category.upper()} Regions:")
    #         for code, start, end in regions:
    #             print(f"{code}: {start} - {end}")
    #     else: # Do a simple print for horizontal lines
    #         print(f"\n{category.upper()}")
    #         for cell in regions:
    #             print(f"{cell[0]} {cell[1]} has line at {round(cell[2],2)}% from the top.")
    #
    #
