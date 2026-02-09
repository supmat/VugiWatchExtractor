import cv2
from ultralytics import YOLO
import numpy as np
import os
from pathlib import Path

# --- Configuration ---
MODEL_PATH = 'last.pt'     # Your trained model
# Input directory containing the images
INPUT_DIR = os.path.join('SlikeSatova', 'SlikeSatovaSession1')
# Output directory for extracted dials
OUTPUT_DIR = 'extracted_dials_session1'

# Tuning Parameters for Smoothness
BLUR_STRENGTH = (5, 5)    # Small blur on the supersampled mask (becomes sub-pixel feathering).
RADIUS_ADJUST = 0.99      # 0.99 cuts very slightly closer to edge, 0.98 was safer but maybe too small.
# ---------------------

def process_image(model, image_path, output_dir):
    try:
        filename = os.path.basename(image_path)
        print(f"Processing: {filename}")
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"  Warning: Could not load {image_path}")
            return

        h_img, w_img = image.shape[:2]

        # 2. Run inference
        results = model(image, verbose=False)
        result = results[0]

        if result.masks is None:
            print("  No dial detected.")
            return

        # 3. Find best detection
        scores = result.boxes.conf.cpu().numpy()
        best_index = np.argmax(scores)
        best_mask = result.masks[best_index]
        polygon = best_mask.xy[0].astype(np.int32)

        # --- PHASE 2: REFINEMENT AND SMOOTHING (SUPERSAMPLED) ---

        # A. Robust Geometry Fitting
        # Use fitEllipse which is more robust for perspective-tilted dials than minEnclosingCircle
        if len(polygon) < 5:
            # Fallback for too few points (ellipse needs 5)
            (x_center, y_center), radius_float = cv2.minEnclosingCircle(polygon)
            axes = (radius_float, radius_float)
            angle = 0
            center = (x_center, y_center)
        else:
            (x_center, y_center), (MA, ma), angle = cv2.fitEllipse(polygon)
            center = (x_center, y_center)
            # fitEllipse returns diameters, we need radii
            # slightly shrink to cut inside bezel
            axes = ((MA / 2) * RADIUS_ADJUST, (ma / 2) * RADIUS_ADJUST)

        # B. Supersampled Mask Generation
        # We create a mask 4x larger, draw the shape, blur slightly, then downscale.
        # This produces extremely high quality "anti-aliasing".
        SS_FACTOR = 4
        h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
        ss_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)

        # Scale geometry for supersampled space
        ss_center = (int(x_center * SS_FACTOR), int(y_center * SS_FACTOR))
        ss_axes = (int(axes[0] * SS_FACTOR), int(axes[1] * SS_FACTOR))

        # Draw filled white ellipse
        cv2.ellipse(ss_mask, ss_center, ss_axes, angle, 0, 360, 255, -1, lineType=cv2.LINE_AA)

        # Optional: Very slight blur on the high-res mask to soften the pixel edge just a touch
        # A small blur here becomes sub-pixel feathering in the final image.
        ss_blur_size = (int(BLUR_STRENGTH[0] * SS_FACTOR // 4) | 1, int(BLUR_STRENGTH[1] * SS_FACTOR // 4) | 1)
        if ss_blur_size[0] > 1:
            ss_mask = cv2.GaussianBlur(ss_mask, ss_blur_size, 0)

        # Resize back to original resolution using INTER_AREA (best for downsampling)
        smooth_mask = cv2.resize(ss_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

        # --- PHASE 3: COMBINE AND CROP ---

        # A. Merge RGB with the new Smooth Mask as Alpha
        b, g, r = cv2.split(image)
        rgba = cv2.merge([b, g, r, smooth_mask])

        # B. Crop to the bounding box of the GEOMETRY
        # Calculate bounding rect of the rotated ellipse
        # (Converting ellipse parameters to bounding box is complex, strict box of rotated rect)
        # Simplified: max axis radius is the conservative crop
        max_rad = max(axes) if isinstance(axes, tuple) else radius_float
        padding = 10 # small padding
        
        x_c_int, y_c_int = int(center[0]), int(center[1])
        rad_int = int(max_rad + padding)

        x_crop = max(0, x_c_int - rad_int)
        y_crop = max(0, y_c_int - rad_int)
        w_crop = min(w_img, x_c_int + rad_int) - x_crop
        h_crop = min(h_img, y_c_int + rad_int) - y_crop

        if w_crop > 0 and h_crop > 0:
            cropped_dial = rgba[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
            
            # C. Save
            output_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_dial.png")
            cv2.imwrite(output_filename, cropped_dial)
            print(f"  Success! Saved to: {output_filename}")
        else:
            print("  Error: Crop area invalid.")

    except Exception as e:
        print(f"  Error processing {image_path}: {e}")

def main():
    # 1. Load model once
    try:
        if not os.path.exists(MODEL_PATH):
             raise Exception(f"Model file '{MODEL_PATH}' not found.")
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Create output directory
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    # Check input directory
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory '{INPUT_DIR}' does not exist.")
        return

    # Iterate over images
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print(f"No image files found in {INPUT_DIR}")
        return

    print(f"Found {len(files)} images. Starting batch processing...")
    
    for filename in files:
        image_path = os.path.join(INPUT_DIR, filename)
        process_image(model, image_path, OUTPUT_DIR)
        
    print("\nBatch processing complete.")

if __name__ == '__main__':
    main()