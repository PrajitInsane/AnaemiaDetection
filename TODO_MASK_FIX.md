# Mask Fix TODO List

## Task: Fix morphological operations to shrink masks to actual cell boundaries

### Steps:
1. [x] Read the current morphological operations code in predict_rbc.py
2. [x] Fix the morphological operations order (erosion first, then minimal dilation)
3. [ ] Test the changes

### Details:
- Current problem: MORPH_CLOSE (dilation + erosion) was applied first, which EXPANDS the mask
- Solution: Apply erosion first to shrink masks to actual cell boundaries, then minimal dilation to smooth edges

### Changes made:
- Replaced cv2.MORPH_CLOSE with cv2.erode (shrinks masks)
- Replaced cv2.MORPH_OPEN with minimal cv2.dilate (smooths edges without expanding)
- Uses smaller kernel (2x2) for final dilation to keep masks tight

### Files modified:
- predict_rbc.py (apply_mask_refinement function)

