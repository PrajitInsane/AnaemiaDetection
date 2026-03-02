# Fix Implementation TODO

## Task: Fix identified issues in RBC detection pipeline

---

## Issues Fixed:

### 1. ✅ YOLO Conversion Script Issue - Adaptive Radius
- [x] Fixed yoloconversion.py to use adaptive radius based on RBC type
- [x] Removed constant RADIUS = 30
- [x] Added RBC_TYPE_RADII dictionary with type-specific radii:
  - Normal cell: 35
  - Macrocyte: 45 (larger)
  - Microcyte: 20 (smaller)
  - Spherocyte: 28 (spherical)
  - Elliptocyte: 38 (elongated)
  - etc.

### 2. ✅ Performance Bottleneck - Vectorized resolve_overlapping_masks
- [x] Replaced nested Python loops with vectorized NumPy operations
- [x] Uses np.argmax() for pixel assignment - O(1) per pixel instead of O(n*m*w*h)
- [x] Massive performance improvement for large images with many detections

### 3. ✅ Secondary Pass Coverage Map Fix
- [x] Fixed coverage map to use actual mask coverage instead of just boxes
- [x] Added proper boundary checking with np.maximum for overlapping regions
- [x] Added fallback to box-based coverage if masks not available
- [x] Now runs second pass even without contours to catch missed cells

### 4. ✅ Multi-scale Result Handling Fix
- [x] Already had proper handling in merge_multi_scale_results
- [x] Uses proper NMS for deduplication across scales

### 5. ✅ Soft-NMS Implementation
- [x] Added custom Soft-NMS implementation (compute_iou + soft_nms functions)
- [x] Uses Gaussian decay: score = score * exp(-(iou^2)/sigma)
- [x] Replaces Hard NMS in all three locations:
  - merge_multi_scale_results
  - secondary_detection_pass
  - predict_single_image final NMS
- [x] Falls back to Hard NMS if Soft-NMS fails

### 6. ✅ Removed Watershed Separation
- [x] Removed watershed_separation function calls from pipeline
- [x] Removed watershed-related code blocks
- [x] Kept the function definition for reference but it's not called

---

## Files Modified:
1. **yoloconversion.py** - Adaptive radius based on RBC type
2. **predict_rbc.py** - All other fixes:
   - Vectorized resolve_overlapping_masks
   - Fixed secondary pass coverage map
   - Added Soft-NMS implementation
   - Removed watershed separation

## Benefits:
- Faster inference with vectorized operations
- Better handling of overlapping RBC cells with Soft-NMS
- More accurate coverage detection for secondary pass
- Better polygon generation for different RBC morphologies

