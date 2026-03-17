# Table Structure Analysis and Cell Detection System

This system is designed to analyze tabular images, detect cell structures, and extract various types of information including highlighted regions, markers, and text content. The system consists of two main classes: `Transliteration` and `CellAnalysis`.

## Core Components

### 1. Transliteration Class

The `Transliteration` class is responsible for processing and analyzing table structures in images.

#### Key Features:
- Image rotation correction
- Table structure detection
- Cell coordinate identification
- Metadata extraction using LLM (GPT-4o)
- Marker detection and color analysis

#### Main Methods:

##### `__init__(self, image)`
- Initializes the class with an input image
- Performs automatic rotation correction using line detection
- Uses OpenCV's Hough Transform (`cv2.HoughLinesP`) to detect lines
- Parameters used:
  - `rho=1`: Distance resolution in pixels
  - `theta=np.pi/180`: Angle resolution in radians
  - `threshold=100`: Minimum number of intersections to detect a line

##### `find_translation_values()`
- Determines the translation values needed to align detected table structure with a base mask
- Uses image registration techniques to find optimal alignment
- Implementation details:
  - Uses `cv2.bitwise_and` for calculating overlap between masks
  - Employs error calculation functions for horizontal and vertical alignment
  - Returns translation coordinates as (dx, dy)

##### `get_cell_coordinates()`
- Extracts and labels individual cell coordinates from the table
- Uses contour detection and polygon approximation
- Key internal functions:
  - `cv2.findContours`: Detects cell boundaries
  - `cv2.approxPolyDP`: Approximates contours to polygons
  - `cv2.boundingRect`: Gets bounding rectangles for cells
  - Returns labeled polygons with row and column information

##### `get_metadata_from_llm()`
- Extracts metadata information from the image using GPT-4o
- Processes includes:
  - Image conversion to base64
  - API communication with OpenAI
  - JSON response parsing
- Returns structured metadata including target, date, and GPS information

### 2. CellAnalysis Class

The `CellAnalysis` class handles detailed analysis of individual cells within the table.

#### Key Methods:

##### `_extract_color_information(self, cell)`
- Analyzes color information from cell images
- Implementation details:
  - Converts BGR to RGB using `cv2.cvtColor`
  - Calculates mean and standard deviation of color channels
  - Returns color statistics as tuples

##### `_detect_markers(self, cell)`
- Detects various markers in cells (dots, slashes, horizontal lines)
- Uses connected component analysis
- Key OpenCV functions used:
  - `cv2.adaptiveThreshold`: For binary image creation
  - `cv2.connectedComponentsWithStats`: For component analysis
- Returns dictionary with marker detection results

##### `read_cell(self, coordinates_list)`
- Extracts and analyzes a specific cell using provided coordinates
- Process:
  1. Creates mask using coordinates
  2. Extracts cell region using `cv2.bitwise_and`
  3. Performs color and marker analysis
  4. Returns comprehensive cell analysis results

## Key Internal OpenCV Functions Explained

### Image Processing Functions

#### `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)`
- Converts image between color spaces
- BGR2GRAY: Converts from BGR (Blue-Green-Red) to grayscale
- BGR2RGB: Converts from BGR to RGB color space

#### `cv2.adaptiveThreshold()`
- Parameters:
  - `maxValue`: Maximum value for pixels
  - `adaptiveMethod`: ADAPTIVE_THRESH_MEAN_C or ADAPTIVE_THRESH_GAUSSIAN_C
  - `thresholdType`: Usually THRESH_BINARY or THRESH_BINARY_INV
  - `blockSize`: Size of pixel neighborhood
  - `C`: Constant subtracted from mean

#### `cv2.findContours()`
- Finds contours in binary images
- Parameters:
  - `mode`: Contour retrieval mode (e.g., RETR_EXTERNAL, RETR_TREE)
  - `method`: Contour approximation method
- Returns contours and hierarchy information

### Drawing Functions

#### `cv2.polylines()`
- Draws polygonal curves on images
- Parameters:
  - `img`: Target image
  - `pts`: Array of polygonal curves
  - `isClosed`: Whether to close the polygon
  - `color`: Line color (B,G,R)
  - `thickness`: Line thickness

#### `cv2.rectangle()`
- Draws rectangles on images
- Parameters:
  - `img`: Target image
  - `pt1`: Top-left corner
  - `pt2`: Bottom-right corner
  - `color`: Rectangle color
  - `thickness`: Line thickness

## Usage Example

```python
# Load an image
image = cv2.imread("table_image.png")

# Create Transliteration instance
trans = Transliteration(image)

# Get cell coordinates
coordinates = trans.get_cell_coordinates()

# Analyze highlighted regions
regions = trans.describe_table()

# Process specific cells
cell_analyzer = CellAnalysis(image)
cell_info = cell_analyzer.read_cell(coordinates['r1,c1'][0])
```

## Dependencies
- OpenCV (cv2)
- NumPy
- OpenAI
- PIL (Python Imaging Library)
- yaml
- pickle

## Important Notes

1. The system requires a base mask file at "pipeline/table_structure/skeletonized_lines.png"
2. OpenAI API key must be properly configured
3. YAML configuration file expected at "pipeline/table_structure/headers.yaml"
4. System parameters are defined in external configuration

## Error Handling

The system includes various error checks:
- Invalid input image validation
- Empty cell detection
- API response validation
- File existence checking

## Limitations

1. Requires well-structured table images that are all created from the same base template
2. Dependent on external API services (for metadata extraction - This is the only way to deal with Swahili language)
3. Assumes specific table format and structure
4. May need parameter tuning for different image types - This is an ongoing process to get the right accuracy for different types of images
