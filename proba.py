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
BLUR_STRENGTH = (5, 5)
RADIUS_ADJUST = 0.99

# Generative AI Tuning
ENABLE_GENERATION = True    # Set to False to only do extraction
PROMPT = "Product photography, close up shot of a watch dial, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd, clean, deep color"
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

    def generate(self, image_bgr, alpha_mask):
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
            PROMPT,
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
            print("  No dial detected (No masks found).")
            return

        # 3. Find best detection
        scores = result.boxes.conf.cpu().numpy()
        if len(scores) == 0:
            print("  No detections found.")
            return
            
        best_index = np.argmax(scores)
        best_mask = result.masks[best_index]

        # SAFETY CHECK 2: Ensure the mask has valid polygon data
        # In some versions, .xy can be empty or None if the mask is too small/invalid
        if not hasattr(best_mask, 'xy') or best_mask.xy is None or len(best_mask.xy) == 0:
            print("  Warning: Detected object has no valid polygon mask.")
            return
            
        polygon = best_mask.xy[0].astype(np.int32)
        
        # SAFETY CHECK 3: Ensure polygon has points
        if polygon is None or len(polygon) == 0:
            print("  Warning: Polygon points are empty.")
            return

        # --- PHASE 2: REFINEMENT ---
        if len(polygon) < 5:
            (x_center, y_center), radius_float = cv2.minEnclosingCircle(polygon)
            axes = (radius_float, radius_float)
            angle = 0
            center = (x_center, y_center)
        else:
            # fitEllipse can sometimes fail if points are collinear
            try:
                (x_center, y_center), (MA, ma), angle = cv2.fitEllipse(polygon)
                center = (x_center, y_center)
                axes = ((MA / 2) * RADIUS_ADJUST, (ma / 2) * RADIUS_ADJUST)
            except cv2.error:
                # Fallback if ellipse fitting fails
                (x_center, y_center), radius_float = cv2.minEnclosingCircle(polygon)
                axes = (radius_float, radius_float)
                angle = 0
                center = (x_center, y_center)

        # Supersampled Mask Generation
        SS_FACTOR = 4
        h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
        ss_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)

        ss_center = (int(x_center * SS_FACTOR), int(y_center * SS_FACTOR))
        ss_axes = (int(axes[0] * SS_FACTOR), int(axes[1] * SS_FACTOR))

        cv2.ellipse(ss_mask, ss_center, ss_axes, angle, 0, 360, 255, -1, lineType=cv2.LINE_AA)

        ss_blur_size = (int(BLUR_STRENGTH[0] * SS_FACTOR // 4) | 1, int(BLUR_STRENGTH[1] * SS_FACTOR // 4) | 1)
        if ss_blur_size[0] > 1:
            ss_mask = cv2.GaussianBlur(ss_mask, ss_blur_size, 0)

        smooth_mask = cv2.resize(ss_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

        # --- PHASE 3: CROP AND PREPARE FOR AI ---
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
            cropped_mask = smooth_mask[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]

            # Save Raw Extraction
            b, g, r = cv2.split(cropped_img)
            rgba_raw = cv2.merge([b, g, r, cropped_mask])
            
            raw_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_raw.png")
            cv2.imwrite(raw_filename, rgba_raw)
            print(f"  Saved raw extraction: {raw_filename}")

            # --- PHASE 4: AI GENERATION ---
            if generator:
                print(f"  Running AI Generation for {filename}...")
                generated_bgr = generator.generate(cropped_img, cropped_mask)
                gb, gg, gr = cv2.split(generated_bgr)
                rgba_gen = cv2.merge([gb, gg, gr, cropped_mask])
                gen_filename = os.path.join(gen_output_dir, f"{os.path.splitext(filename)[0]}_studio.png")
                cv2.imwrite(gen_filename, rgba_gen)
                print(f"  AI Success! Saved: {gen_filename}")

        else:
            print("  Error: Crop area invalid.")

    except Exception as e:
        import traceback
        traceback.print_exc() # Print full error to see exactly where it fails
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