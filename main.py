import cv2
from ultralytics import YOLO
import numpy as np
import os
import torch
from PIL import Image
from diffusers import StableDiffusionXLControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler

MODEL_PATH = 'last.pt'     
INPUT_DIR = 'SlikeSatova'
OUTPUT_DIR = 'extracted_dials_session1'
GEN_OUTPUT_DIR = 'generated_studio_dials'

BLUR_STRENGTH = (2, 2)
RADIUS_ADJUST = 0.99

ENABLE_GENERATION = True    
DEFAULT_PROMPT = "Product photography, close up shot of a watch dial, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd, clean, deep color"
NEGATIVE_PROMPT = "warm lighting, yellow reflections, blurry, noisy, grainy, low quality, cartoon, messy, leather box reflection, shadow, lowres"
STRENGTH = 0.7             
GUIDANCE_SCALE = 7.5


class StudioGenerator:
    """Klasa zadužena za obradu ekstrahiranih slika pomoću generativne umjetne inteligencije (SDXL + ControlNet)"""
    def __init__(self):
        print("Ucitavanje Generativnih AI Modela...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Zakljucavanje slike da SDXL ne promjeni oblik slike (Canny Edge Detection)
        self.controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0", 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        
        # Inicijalizacija osnovnog Stable Diffusion XL modela
        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=self.controlnet,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )

        # Generiranje slika u manjim koracima, brze uz bolje matematicke konfiguracije
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(self.device)
        print("AI Modeli uspjesno ucitani.")

    def generate(self, image_bgr, alpha_mask, prompt=DEFAULT_PROMPT):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        #  Pronalazak rubova (Canny) za ControlNet
        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        canny_edges = cv2.Canny(image_gray, 100, 200)
        canny_edges = np.stack([canny_edges] * 3, axis=2)
        pil_control = Image.fromarray(canny_edges)

        #  Pokretanje generiranja slike 
        generated_pil = self.pipe(
            prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=pil_image,         
            control_image=pil_control, 
            strength=STRENGTH,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=30
        ).images[0]

        # Pretvaranje nazad u OpenCV format (BGR)
        generated_bgr = cv2.cvtColor(np.array(generated_pil), cv2.COLOR_RGB2BGR)
        
        # Skaliranje ako je generiranje promjenio rezoluciju 
        generated_bgr = cv2.resize(generated_bgr, (image_bgr.shape[1], image_bgr.shape[0]))
        
        return generated_bgr

def process_image(model, generator, image_path, output_dir, gen_output_dir):
    """Funkcija zadužena za obradu pojedinačne slike: detekciju, rezanje maske i AI uljepšavanje"""
    try:
        filename = os.path.basename(image_path)
        print(f"Obrada: {filename}")
        
        # Ucitavanje originalne slike
        image = cv2.imread(image_path)
        if image is None:
            print(f"##### Nije moguce ucitati {image_path}")
            return

        h_img, w_img = image.shape[:2]

        # YOLO predikcija
        results = model(image, verbose=False)
        result = results[0]

        if result.masks is None:
            print("##### Nema detektiranih maski.")
            return

        best_indices = {} 
        
        # Imena klasa za model (trenutno: dial (brojčanik) ili case (kućište))
        names = model.names
        
        for i, cls_num in enumerate(result.boxes.cls):
            class_name = names[int(cls_num)].lower()

            # Postotak sigurnosti YOLO modela
            conf = float(result.boxes.conf[i])
            
            target_key = None
            if 'dial' in class_name:
                target_key = 'dial'
            elif 'case' in class_name:
                target_key = 'case'
                
            # Provjera i čuvanje samo onih objekata s najvišim postotkom sigurnosti
            if target_key:
                if target_key not in best_indices:
                    best_indices[target_key] = (i, conf)
                else:
                    if conf > best_indices[target_key][1]:
                        best_indices[target_key] = (i, conf)

        if not best_indices:
            print("##### Nisu pronadene detekcije za 'dial' ili 'case'.")
            return

        def get_polygon(idx):
             """Pomoćna funkcija za izvlačenje poligona maske iz YOLO rezultata"""
             mask = result.masks[idx]
             if not hasattr(mask, 'xy') or mask.xy is None or len(mask.xy) == 0:
                 return None
             return mask.xy[0].astype(np.int32)

        # Varijable potrebne za operaciju oduzimanja maski kod detekcije kucista
        dial_center = None
        dial_axes = None
        dial_angle = 0
        dial_polygon = None
        
        # --- OBRADA BROJCANIKA  ---
        if 'dial' in best_indices:
            idx, conf = best_indices['dial']
            dial_polygon = get_polygon(idx)
            
            if dial_polygon is not None and len(dial_polygon) > 0:
                print(f"##### Pronaden brojcanik (vjerojatnost={conf:.2f}). Ekstraktiranje...")
                
                # Prilagodavanje elipse brojčaniku
                if len(dial_polygon) < 5:
                    (x_center, y_center), radius_float = cv2.minEnclosingCircle(dial_polygon)
                    axes = (radius_float, radius_float)
                    angle = 0
                    center = (x_center, y_center)
                else:
                    try:
                        # cv2.fitEllipse pokusava napraviti idealan krug/elipsu od maske
                        (x_center, y_center), (MA, ma), angle = cv2.fitEllipse(dial_polygon)
                        center = (x_center, y_center)
                        axes = ((MA / 2) * RADIUS_ADJUST, (ma / 2) * RADIUS_ADJUST)
                    except cv2.error:
                        (x_center, y_center), radius_float = cv2.minEnclosingCircle(dial_polygon)
                        axes = (radius_float, radius_float)
                        angle = 0
                        center = (x_center, y_center)
                
                dial_center = center
                dial_axes = axes
                dial_angle = angle

                # Povecanje kvalitete rubova maske pomoću "Super-Sampling" tehnike
                SS_FACTOR = 4
                h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
                ss_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)
                ss_center = (int(x_center * SS_FACTOR), int(y_center * SS_FACTOR))
                ss_axes = (int(axes[0] * SS_FACTOR), int(axes[1] * SS_FACTOR))
                cv2.ellipse(ss_mask, ss_center, ss_axes, angle, 0, 360, 255, -1, lineType=cv2.LINE_AA)
                
                # Zamucivanje velikih rubova za još bolji i "meksi" protok piksela (Anti-Aliasing)
                ss_blur_size = (int(BLUR_STRENGTH[0] * SS_FACTOR // 4) | 1, int(BLUR_STRENGTH[1] * SS_FACTOR // 4) | 1)
                if ss_blur_size[0] > 1:
                    ss_mask = cv2.GaussianBlur(ss_mask, ss_blur_size, 0)
                
                # Vracanje velicine nazad u original (smanjivanje)
                dial_mask_smooth = cv2.resize(ss_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

                max_rad = max(axes) if isinstance(axes, tuple) else radius_float
                padding = 10
                x_c_int, y_c_int = int(center[0]), int(center[1])
                rad_int = int(max_rad + padding)
                
                # Sigurnosne mjere kako izrez ne bi izašao iz granica slike
                x_crop = max(0, x_c_int - rad_int)
                y_crop = max(0, y_c_int - rad_int)
                w_crop = min(w_img, x_c_int + rad_int) - x_crop
                h_crop = min(h_img, y_c_int + rad_int) - y_crop

                # Ako imamo validan preostao izrez, napravimo sliku i masku
                if w_crop > 0 and h_crop > 0:
                    cropped_img = image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    cropped_mask = dial_mask_smooth[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    
                    b, g, r = cv2.split(cropped_img)
                    rgba_raw = cv2.merge([b, g, r, cropped_mask])
                    raw_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_dial_raw.png")
                    cv2.imwrite(raw_filename, rgba_raw)
                    print(f"    Spremljen brojcanik: {raw_filename}")
                    
                    # Generiraj ljepšu verziju sa AI ako je ta opcija omogućena
                    if generator:
                        print(f"    Uljepšavanje brojcanika...")
                        dial_prompt = "Product photography, close up shot of a watch dial, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd, clean, deep color"
                        generated_bgr = generator.generate(cropped_img, cropped_mask, prompt=dial_prompt)
                        gb, gg, gr = cv2.split(generated_bgr)
                        rgba_gen = cv2.merge([gb, gg, gr, cropped_mask])
                        gen_filename = os.path.join(gen_output_dir, f"{os.path.splitext(filename)[0]}_dial_studio.png")
                        cv2.imwrite(gen_filename, rgba_gen)
                        print(f"Spremljen studio brojcanik u: {gen_filename}")
            else:
                 print("Nije prepoznat brojcanik.")

        # --- OBRADA KUĆIŠTA ( CASE ) ---
        if 'case' in best_indices:
            idx, conf = best_indices['case']
            case_polygon = get_polygon(idx)
            
            if case_polygon is not None and len(case_polygon) > 0:
                print(f" Pronađeno kuciste (vjerojatnost={conf:.2f}). Ekstrtakcija uz Super-Sampling...")

                # Douglas-Peucker algoritam za ravnanje nazubljenih rubova ali ostavljanje čistog "šiljastog" ugla
                epsilon = 0.002 * cv2.arcLength(case_polygon, True)
                approx_poly = cv2.approxPolyDP(case_polygon, epsilon, True)

                SS_FACTOR = 4
                h_ss, w_ss = h_img * SS_FACTOR, w_img * SS_FACTOR
                ss_case_mask = np.zeros((h_ss, w_ss), dtype=np.uint8)
                
                # Crtanje baznog povećenog poligona za kućište
                ss_case_poly = (approx_poly * SS_FACTOR).astype(np.int32)
                cv2.fillPoly(ss_case_mask, [ss_case_poly], 255, lineType=cv2.LINE_AA)

                # Ako smo obradili i brojčanik, ODUZIMAMO ga (Booleova operacija crtanja 0 boje - crne rupe)
                if dial_center is not None or dial_polygon is not None:
                    if dial_center is not None:
                         ss_cx = int(dial_center[0] * SS_FACTOR)
                         ss_cy = int(dial_center[1] * SS_FACTOR)
                         ss_ax1 = int(dial_axes[0] * 3.7)
                         ss_ax2 = int(dial_axes[1] * 3.7)
                         
                         cv2.ellipse(ss_case_mask, (ss_cx, ss_cy), (ss_ax1, ss_ax2), 
                                   dial_angle, 0, 360, 0, -1, lineType=cv2.LINE_AA)
                    elif dial_polygon is not None:
                         ss_dial_poly = (dial_polygon * SS_FACTOR).astype(np.int32)
                         cv2.fillPoly(ss_case_mask, [ss_dial_poly], 0, lineType=cv2.LINE_AA)

                # Lagano zamućenje (blurovanje) rubova kako kućište ne bi bilo oštro zarezano
                ss_blur_w = int(BLUR_STRENGTH[0] * SS_FACTOR) | 1
                ss_blur_h = int(BLUR_STRENGTH[1] * SS_FACTOR) | 1
                
                ss_case_mask = cv2.GaussianBlur(ss_case_mask, (ss_blur_w, ss_blur_h), 0)

                # Vraćanje nazad na normalnu rezoluciju
                case_mask = cv2.resize(ss_case_mask, (w_img, h_img), interpolation=cv2.INTER_AREA)

                rect = cv2.boundingRect(case_polygon)
                x, y, w, h = rect
                pad = 20  # Veći padding oko kućišta nego za brojčanik
                
                # Sigurnosne mjere kod cropa
                x_crop = max(0, x - pad)
                y_crop = max(0, y - pad)
                w_crop = min(w_img, x + w + 2*pad) - x_crop
                h_crop = min(h_img, y + h + 2*pad) - y_crop

                if w_crop > 0 and h_crop > 0:
                    cropped_case_img = image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    cropped_case_mask = case_mask[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]

                    b, g, r = cv2.split(cropped_case_img)
                    rgba_case_raw = cv2.merge([b, g, r, cropped_case_mask])
                    case_raw_filename = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_case_raw.png")
                    cv2.imwrite(case_raw_filename, rgba_case_raw)
                    print(f"Spremljeno kuciste bez modifikacije: {case_raw_filename}")
                    
                    # Generiraj AI sliku pod idealnom rasvjetom (ako je omogućeno)
                    if generator:
                         print(f"Uljepsavanje kucista...")
                         case_prompt = "Product photography, close up shot of a watch case, metal, steel, polished, studio lighting, softbox reflections, highly detailed, sharp focus, hyper realistic, 8k uhd"
                         
                         generated_bgr = generator.generate(cropped_case_img, cropped_case_mask, prompt=case_prompt)
                         gb, gg, gr = cv2.split(generated_bgr)
                         rgba_gen = cv2.merge([gb, gg, gr, cropped_case_mask])
                         case_gen_filename = os.path.join(gen_output_dir, f"{os.path.splitext(filename)[0]}_case_studio.png")
                         cv2.imwrite(case_gen_filename, rgba_gen)
                         print(f"Spremljen studio kuciste: {case_gen_filename}")
            else:
                 print("Nije pronadeno kuciste.")

    except Exception as e:
        import traceback
        traceback.print_exc() 
        print(f"Greska kod obrade {image_path}: {e}")

def main():
    try:
        # Inicijalizacija YOLOv8 Modela s podešenim 'last.pt' težinama detekcije
        if not os.path.exists(MODEL_PATH):
             raise Exception(f"Datoteka modela '{MODEL_PATH}' nije pronadena.")
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Greska pri ucitavanju YOLO modela: {e}")
        return

    # Opcionalno učitavanje Generativnog AI generatora
    generator = None
    if ENABLE_GENERATION:
        try:
            generator = StudioGenerator()
        except Exception as e:
            print(f"Greska pri ucitavanju AI Generatora (Diffusers): {e}")
            print("Provjerite jesu li biblioteke instalirane: pip install diffusers transformers accelerate torch")
            return

    # Kreiranje foldera ako ne postoje
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    if ENABLE_GENERATION and not os.path.exists(GEN_OUTPUT_DIR):
        os.makedirs(GEN_OUTPUT_DIR)

    if not os.path.exists(INPUT_DIR):
        print(f"Greska: direktorij '{INPUT_DIR}' ne postoji.")
        return

    # Gledaj samo ove formate slikovnih datoteka
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print(f"Nisu pronadene slike u {INPUT_DIR}")
        return

    print(f"Pronadeno {len(files)} slika. Krece obrada...")
    
    # Kroz listu prolazi sliku po sliku i pokreće 'process_image'
    for filename in files:
        image_path = os.path.join(INPUT_DIR, filename)
        process_image(model, generator, image_path, OUTPUT_DIR, GEN_OUTPUT_DIR)
    

if __name__ == '__main__':
    main()