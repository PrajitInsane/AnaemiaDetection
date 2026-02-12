# Fix NameError in secondary_detection_pass

## Issue
`NameError: name 'classes' is not defined` at line 608 in `secondary_detection_pass` function

## Root Cause
- `classes` is not passed as a parameter to `secondary_detection_pass`
- The function tries to use `classes` in concatenation but it's never defined
- Function returns 3 values but should return 4 (including classes)

## Fix Plan

### Step 1: Add `classes` parameter to `secondary_detection_pass` function
- Update function signature to include `classes: np.ndarray`
- ✅ COMPLETED

### Step 2: Fix line 608 concatenation
- Change `all_classes = np.concatenate([classes, new_classes])` to use the parameter
- ✅ COMPLETED - Already used `classes` which now refers to the parameter

### Step 3: Update return statement
- Return `all_boxes, all_classes, all_confidences, all_masks` (4 values)
- ✅ COMPLETED

### Step 4: Update caller in `predict_single_image`
- Pass `classes` to `secondary_detection_pass`
- Receive 4 return values from the function
- ✅ COMPLETED

## Status
- [x] Step 1: Add classes parameter to function
- [x] Step 2: Fix line 608 concatenation
- [x] Step 3: Update return statement to return classes
- [x] Step 4: Update caller in predict_single_image
- [x] Test the fix (syntax check passed)

