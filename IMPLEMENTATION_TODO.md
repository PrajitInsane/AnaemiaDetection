# Implementation TODO: Complete Cell Detection System

## Task: Ensure ALL cells are detected with high confidence

---

## Step 1: Update config.yaml
- [ ] Set epochs=300
- [ ] Set conf_thres=0.15 (lower for more detections)
- [ ] Set iou_thres=0.25 (allow more overlap)
- [ ] Set max_det=1000
- [ ] Add multi-scale inference settings

## Step 2: Update predict_rbc.py - Multi-Scale Detection
- [ ] Add multi_scale_inference() function
- [ ] Run inference at 640, 896, 1280
- [ ] Merge detections from all scales
- [ ] NMS across all scale results

## Step 3: Update predict_rbc.py - Secondary Detection Pass
- [ ] Add secondary_detection_pass() function
- [ ] First pass: Standard detection
- [ ] Second pass: Lower threshold (0.03) for uncovered regions
- [ ] Merge results

## Step 4: Update predict_rbc.py - Mask Refinement
- [ ] Add clip_masks_to_bboxes() function
- [ ] Ensure masks don't extend beyond bounding boxes
- [ ] Add morphological cleanup

## Step 5: Update predict_rbc.py - Overlap Resolution
- [ ] Add resolve_overlapping_masks() function
- [ ] Split masks at intersection boundaries
- [ ] Assign each pixel to highest confidence cell

## Step 6: Update predict_rbc.py - Confidence Boosting
- [ ] Add boost_confidence() function
- [ ] Calculate mask quality metrics (fill ratio, shape)
- [ ] Boost confidence for high-quality masks

## Step 7: Update predict_rbc.py - Watershed for Clumped Cells
- [ ] Add watershed_separation() function
- [ ] Detect clumped cells
- [ ] Separate using distance transform and markers

## Step 8: Update predict_rbc.py - Main Pipeline Integration
- [ ] Integrate all functions in predict_single_image()
- [ ] Add confidence statistics reporting
- [ ] Add visualization of detection quality

## Step 9: Update train_rbc.py
- [ ] Set epochs=300
- [ ] Verify other parameters are optimized

## Step 10: Documentation
- [ ] Update comments in all modified files
- [ ] Add usage instructions

---

## Expected Results:
- **Detection Rate:** >98% of cells detected
- **Confidence:** Mean confidence >0.5
- **Overlap Handling:** Each cell has distinct mask
- **No Missing Cells:** Secondary pass catches faint/small cells

---

## Implementation Priority:
1. config.yaml (5 min)
2. Multi-scale detection (30 min)
3. Secondary detection pass (20 min)
4. Mask refinement (20 min)
5. Overlap resolution (20 min)
6. Confidence boosting (15 min)
7. Watershed separation (20 min)
8. Integration (30 min)

**Total Estimated Time: 2.5-3 hours**

