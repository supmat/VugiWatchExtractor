import cv2
from ultralytics import YOLO
import numpy as np
import os
import torch
from PIL import Image
from diffusers import StableDiffusionXLControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler

# --- Configuration ---
MODEL_PATH = 'last.pt'      # Your trained YOLO model
INPUT_DIR = os.path.join('SlikeSatova', 'SlikeSatovaSession1')
OUTPUT_DIR = 'extracted_dials_session1'
GEN_OUTPUT_DIR = 'generated_studio_dials' # New folder for AI results

# Extraction Tuning
BLUR_STRENGTH = (2, 2)
RADIUS_ADJUST = 0.99

# Generative AI Tuning
ENABLE_GENERATION = True    # Set to False to only do extraction
DEFAULT_PROMPT = "Product photography, close up shot of a watch dial, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd, clean, deep color"
NEGATIVE_PROMPT = "warm lighting, yellow reflections, blurry, noisy, grainy, low quality, cartoon, messy, leather box reflection, shadow, lowres"
STRENGTH = 0.7             # 0.3 - 0.5 is best. Higher = more creativity, Lower = closer to original color.
GUIDANCE_SCALE = 7.5
# ---------------------

class StudioGenerator:
    def __init__(self):
        print("Loading Generative AI Models... (This may take time)")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load ControlNet (Canny) - locks the geometry
        self.controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0", 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        
        # Load SDXL (Base Model) - generates the texture/lighting
        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=self.controlnet,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        
        # Scheduler for speed/quality balance
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(self.device)
        print("AI Models Loaded Successfully.")

    def generate(self, image_bgr, alpha_mask, prompt=DEFAULT_PROMPT):
        """
        Takes the extracted dial (BGR) and Alpha, runs it through SDXL, 
        and returns a new BGR image with studio lighting.
        """
        # 1. Convert BGR (OpenCV) to RGB (PIL)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # 2. Create Canny Control Map (Edge detection)
        # This tells AI: "Keep these lines exactly here"
        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # Canny thresholds: adjust if lines are missed
        canny_edges = cv2.Canny(image_gray, 100, 200)
        canny_edges = np.stack([canny_edges] * 3, axis=2)
        pil_control = Image.fromarray(canny_edges)

        # 3. Run Generation
        # 'strength' controls how much we overwrite the original image.
        # 0.0 = exact copy, 1.0 = completely new image
        generated_pil = self.pipe(
            prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=pil_image,         # Source for color reference
            control_image=pil_control, # Source for shape reference
            strength=STRENGTH,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=30
        ).images[0]

        # 4. Convert back to OpenCV format
        generated_bgr = cv2.cvtColor(np.array(generated_pil), cv2.COLOR_RGB2BGR)
        
        # 5. Re-apply the original Alpha Mask 
        # (The AI generates a square; we need to cut the circle out again)
        # Ensure sizes match (AI sometimes rounds dimensions)
        generated_bgr = cv2.resize(generated_bgr, (image_bgr.shape[1], image_bgr.shape[0]))
        
        return generated_bgr

def process_image(model, generator, image_path, output_dir, gen_output_dir):
    try:
        filename = os.path.basename(image_path)
        print(f"Processing: {filename}")
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"  Warning: Could not load {image_path}")
            return

        h_img, w_img = image.shape[:2]

        # 2. Run YOLO inference
        results = model(image, verbose=False)
        result = results[0]

        # SAFETY CHECK 1: Ensure masks object exists
        if result.masks is None:
            print("  No masks detected.")
            return

        # Map detections to classes (keep best confidence per class)
        best_indices = {} # {"dial": (idx, conf), "case": (idx, conf)}
        
        # Get class names from model
        names = model.names
        
        for i, cls_num in enumerate(result.boxes.cls):
            class_name = names[int(cls_num)].lower()
            conf = float(result.boxes.conf[i])
            
            target_key = None
            if 'dial' in class_name:
                target_key = 'dial'
            elif 'case' in class_name:
                target_key = 'case'
                
            if target_key:
                if target_key not in best_indices:
                    best_indices[target_key] = (i, conf)
                else:
                    if conf > best_indices[target_key][1]:
                        best_indices[target_key] = (i, conf)

        if not best_indices:
            print("  No 'dial' or 'case' detections found.")
            return

        # --- Helper to get mask polygon ---
        def get_polygon(idx):
             mask = result.masks[idx]
             if not hasattr(mask, 'xy') or mask.xy is None or len(mask.xy) == 0:
                 return None
             return mask.xy[0].astype(np.int32)

        # =========================================================
        # PROCESS DIAL
        # =========================================================
        dial_center = None
        dial_axes = None
        dial_angle = 0
        dial_polygon = None
        
        if 'dial' in best_indices:
            idx, conf = best_indices['dial']
            dial_polygon = get_polygon(idx)
            
            if dial_polygon is not None and len(dial_polygon) > 0:
                print(f"  Found DIAL (conf={conf:.2f}). Extracting...")
                
                # Use existing Ellipse Fitting logic for DIAL
                if len(dial_polygon) < 5:
                    (x_center, y_center), radius_float = cv2.minEnclosingCircle(dial_polygon)
                    axes = (radius_float, radius_float)
                    angle = 0
                    center = (x_center, y_center)
                else:
                    try:
                        (x_center, y_center), (MA, ma), angle = cv2.fitEllipse(dial_polygon)
                        center = (x_center, y_center)
                        axes = ((MA / 2) * RADIUS_ADJUST, (ma / 2) * RADIUS_ADJUST)
                    except cv2.error:
                        (x_center, y_center), radius_float = cv2.minEnclosingCircle(dial_polygon)
                        axes = (radius_float, radius_float)
                        angle = 0
                        center = (x_center, y_center)
                
                # Store geometric props for later use (subtraction)
                dial_center = center
                dial_axes = axes
                dial_angle = angle

                # Supersampled Mask for Dial
                SS_FACTOR = 4
                h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
                ss_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)
                ss_center = (int(x_center * SS_FACTOR), int(y_center * SS_FACTOR))
                ss_axes = (int(axes[0] * SS_FACTOR), int(axes[1] * SS_FACTOR))
                cv2.ellipse(ss_mask, ss_center, ss_axes, angle, 0, 360, 255, -1, lineType=cv2.LINE_AA)
                
                ss_blur_size = (int(BLUR_STRENGTH[0] * SS_FACTOR // 4) | 1, int(BLUR_STRENGTH[1] * SS_FACTOR // 4) | 1)
                if ss_blur_size[0] > 1:
                    ss_mask = cv2.GaussianBlur(ss_mask, ss_blur_size, 0)
                
                dial_mask_smooth = cv2.resize(ss_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

                # Crop logic
                max_rad = max(axes) if isinstance(axes, tuple) else radius_float
                padding = 10
                x_c_int, y_c_int = int(center[0]), int(center[1])
                rad_int = int(max_rad + padding)
                x_crop = max(0, x_c_int - rad_int)
                y_crop = max(0, y_c_int - rad_int)
                w_crop = min(w_img, x_c_int + rad_int) - x_crop
                h_crop = min(h_img, y_c_int + rad_int) - y_crop

                if w_crop > 0 and h_crop > 0:
                    cropped_img = image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    cropped_mask = dial_mask_smooth[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    
                    # Save Raw Dial
                    b, g, r = cv2.split(cropped_img)
                    rgba_raw = cv2.merge([b, g, r, cropped_mask])
                    raw_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_dial_raw.png")
                    cv2.imwrite(raw_filename, rgba_raw)
                    print(f"    Saved raw dial: {raw_filename}")
                    
                    # AI Gen Dial
                    if generator:
                        print(f"    Refining Dial...")
                        # Use DIAL specific prompt
                        dial_prompt = "Product photography, close up shot of a watch dial, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd, clean, deep color"
                        generated_bgr = generator.generate(cropped_img, cropped_mask, prompt=dial_prompt)
                        gb, gg, gr = cv2.split(generated_bgr)
                        rgba_gen = cv2.merge([gb, gg, gr, cropped_mask])
                        gen_filename = os.path.join(gen_output_dir, f"{os.path.splitext(filename)[0]}_dial_studio.png")
                        cv2.imwrite(gen_filename, rgba_gen)
                        print(f"    Saved studio dial: {gen_filename}")
            else:
                 print("  Dial detection has invalid polygon.")

        # =========================================================
        # PROCESS CASE (Scanning for 'case' and removing 'dial')
        # =========================================================
        if 'case' in best_indices:
            idx, conf = best_indices['case']
            case_polygon = get_polygon(idx)
            
            if case_polygon is not None and len(case_polygon) > 0:
                print(f"  Found CASE (conf={conf:.2f}). Extracting with Super-Sampling...")

                # --- Approx Polygon (Reduce Jitter, Keep Corners) ---
                # approxPolyDP reduces vertices to "straighten" lines while keeping corners (lugs).
                epsilon = 0.002 * cv2.arcLength(case_polygon, True)
                approx_poly = cv2.approxPolyDP(case_polygon, epsilon, True)

                # --- Super-Sampled Mask Generation for Case ---
                SS_FACTOR = 4
                h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
                ss_case_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)
                
                # 2. Draw Case Polygon (Scaled)
                ss_case_poly = (approx_poly * SS_FACTOR).astype(np.int32)
                cv2.fillPoly(ss_case_mask, [ss_case_poly], 255, lineType=cv2.LINE_AA)

                # 3. Subtract Dial (Scaled)
                if dial_center is not None or dial_polygon is not None:
                    # We subtract by drawing Black (0) on the mask
                    if dial_center is not None:
                         # Use the ellipse props scaled up
                         ss_cx = int(dial_center[0] * SS_FACTOR)
                         ss_cy = int(dial_center[1] * SS_FACTOR)
                         ss_ax1 = int(dial_axes[0] * SS_FACTOR)
                         ss_ax2 = int(dial_axes[1] * SS_FACTOR)
                         
                         cv2.ellipse(ss_case_mask, (ss_cx, ss_cy), (ss_ax1, ss_ax2), 
                                   dial_angle, 0, 360, 0, -1, lineType=cv2.LINE_AA)
                    elif dial_polygon is not None:
                         ss_dial_poly = (dial_polygon * SS_FACTOR).astype(np.int32)
                         # Optionally smooth dial polygon too if not using ellipse, but ellipse is preferred
                         cv2.fillPoly(ss_case_mask, [ss_dial_poly], 0, lineType=cv2.LINE_AA)

                # 4. Smooth the SS Mask (Blur)
                # We use a larger blur kernel for the case to ensure smooth edges
                # (5, 5) base strength * 4 = ~21px kernel on 4x image (~5px on original)
                ss_blur_w = int(BLUR_STRENGTH[0] * SS_FACTOR) | 1
                ss_blur_h = int(BLUR_STRENGTH[1] * SS_FACTOR) | 1
                
                ss_case_mask = cv2.GaussianBlur(ss_case_mask, (ss_blur_w, ss_blur_h), 0)

                # 5. Downsample to original size
                case_mask = cv2.resize(ss_case_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

                # 6. Crop to Case Bounding Box
                rect = cv2.boundingRect(case_polygon)
                x, y, w, h = rect
                pad = 20 # a bit more padding for case
                x_crop = max(0, x - pad)
                y_crop = max(0, y - pad)
                w_crop = min(w_img, x + w + 2*pad) - x_crop
                h_crop = min(h_img, y + h + 2*pad) - y_crop

                if w_crop > 0 and h_crop > 0:
                    cropped_case_img = image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    cropped_case_mask = case_mask[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]

                    # Save Raw Case
                    b, g, r = cv2.split(cropped_case_img)
                    rgba_case_raw = cv2.merge([b, g, r, cropped_case_mask])
                    case_raw_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_case_raw.png")
                    cv2.imwrite(case_raw_filename, rgba_case_raw)
                    print(f"    Saved raw case: {case_raw_filename}")
                    
                    # AI Gen Case
                    if generator:
                         print(f"    Refining Case...")
                         # Case specific prompt
                         case_prompt = "Product photography, close up shot of a watch case, metal, steel, polished, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd"
                         
                         generated_bgr = generator.generate(cropped_case_img, cropped_case_mask, prompt=case_prompt)
                         gb, gg, gr = cv2.split(generated_bgr)
                         rgba_gen = cv2.merge([gb, gg, gr, cropped_case_mask])
                         case_gen_filename = os.path.join(gen_output_dir, f"{os.path.splitext(filename)[0]}_case_studio.png")
                         cv2.imwrite(case_gen_filename, rgba_gen)
                         print(f"    Saved studio case: {case_gen_filename}")
            else:
                 print("  Case detection has invalid polygon.")

    except Exception as e:
        import traceback
        traceback.print_exc() 
        print(f"  Error processing {image_path}: {e}")

def main():
    # 1. Load YOLO model
    try:
        if not os.path.exists(MODEL_PATH):
             raise Exception(f"Model file '{MODEL_PATH}' not found.")
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return

    # 2. Load Generator (Optional)
    generator = None
    if ENABLE_GENERATION:
        try:
            generator = StudioGenerator()
        except Exception as e:
            print(f"Error loading AI Generator (Diffusers): {e}")
            print("Check if libraries are installed: pip install diffusers transformers accelerate torch")
            return

    # Create output directories
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    if ENABLE_GENERATION and not os.path.exists(GEN_OUTPUT_DIR):
        os.makedirs(GEN_OUTPUT_DIR)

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
        process_image(model, generator, image_path, OUTPUT_DIR, GEN_OUTPUT_DIR)
        
    print("\nBatch processing complete.")

if __name__ == '__main__':
    main()