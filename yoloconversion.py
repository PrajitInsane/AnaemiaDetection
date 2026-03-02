import cv2
import os
import math

IMG_DIR = "Chula-RBC-12-Dataset-main/Dataset"
RAW_LABELS = "Chula-RBC-12-Dataset-main/Label"
SEG_LABELS = "Chula-RBC-12-Dataset-main/YOLO_LABELS"

# Default radius if not calculable from annotations
DEFAULT_RADIUS = 30
NUM_POINTS = 16

# Adaptive radius based on RBC type (in pixels)
# These are typical radii for different RBC morphologies
RBC_TYPE_RADII = {
    0: 35,   # Normal cell - typical biconcave disc
    1: 45,   # Macrocyte - larger than normal
    2: 20,   # Microcyte - smaller than normal
    3: 28,   # Spherocyte - spherical, smaller radius
    4: 32,   # Target cell - similar to normal
    5: 30,   # Stomatocyte - slightly elongated
    6: 38,   # Ovalocyte - slightly larger
    7: 35,   # Teardrop - variable
    8: 30,   # Burr cell - similar to normal with spiky edges
    9: 25,   # Schistocyte - fragmented, smaller
    10: 32,  # Uncategorised - use default
    11: 25,  # Hypochromia - smaller pale cells
    12: 38,  # Elliptocyte - elongated, larger radius
}

os.makedirs(SEG_LABELS, exist_ok=True)


def get_adaptive_radius(cls: int, default: float = DEFAULT_RADIUS) -> float:
    """Get adaptive radius based on RBC type."""
    return RBC_TYPE_RADII.get(int(cls), default)


def calculate_radius_from_bbox(x: float, y: float, w: int, h: int) -> float:
    """
    Calculate approximate radius from bounding box dimensions.
    Uses average of half-width and half-height.
    """
    # Convert normalized coordinates to pixel coordinates
    x_px = x * w
    y_px = y * h
    
    # Estimate radius as average of half-width and half-height
    # This gives a more accurate radius based on actual cell size
    return (w + h) / 4  # Average of half-width and half-height


def generate_polygon(x_center: float, y_center: float, radius: float, 
                    w: int, h: int, num_points: int = NUM_POINTS) -> list:
    """
    Generate polygon points around center with given radius.
    
    Args:
        x_center: Normalized x center (0-1)
        y_center: Normalized y center (0-1)
        radius: Radius in pixels
        w: Image width in pixels
        h: Image height in pixels
        num_points: Number of polygon points
    
    Returns:
        List of normalized polygon coordinates [x1, y1, x2, y2, ...]
    """
    # Convert normalized center to pixel coordinates
    cx_px = x_center * w
    cy_px = y_center * h
    
    polygon = []
    
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        px = cx_px + radius * math.cos(angle)
        py = cy_px + radius * math.sin(angle)
        
        # Clip to image boundaries
        px = min(max(px, 0), w - 1)
        py = min(max(py, 0), h - 1)
        
        # Normalize back to 0-1 range
        polygon.append(px / w)
        polygon.append(py / h)
    
    return polygon


for img_file in os.listdir(IMG_DIR):

    if not img_file.endswith(".jpg"):
        continue

    txt_file = img_file.replace(".jpg", ".txt")
    txt_path = os.path.join(RAW_LABELS, txt_file)

    # ✅ Skip images without annotation
    if not os.path.exists(txt_path):
        continue

    img = cv2.imread(os.path.join(IMG_DIR, img_file))
    h, w, _ = img.shape

    seg_lines = []

    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
                
            x, y, cls = map(float, parts[:3])
            
            # Method 1: Use type-specific radius (more accurate for RBC classification)
            radius = get_adaptive_radius(cls)
            
            # Method 2 (optional): Calculate from image dimensions
            # Uncomment below to use bbox-based radius instead:
            # radius = calculate_radius_from_bbox(x, y, w, h)
            # radius = max(radius, 15)  # Minimum radius
            # radius = min(radius, 60)  # Maximum radius
            
            polygon = generate_polygon(x, y, radius, w, h)
            
            seg_lines.append(
                str(int(cls)) + " " + " ".join(map(str, polygon))
            )

    if seg_lines:
        with open(os.path.join(SEG_LABELS, txt_file), "w") as f:
            f.write("\n".join(seg_lines))

