# VugiWeb - AI Watch Configurator & Studio Generator

Sustav za konfiguraciju satova s integriranom umjetnom inteligencijom za automatsku obradu i generiranje visokokvalitetnih slika.

## 🚀 Opis projekta

Glavni cilj projekta je omogućiti naprednu detekciju, obradu i vizualizaciju ručnih satova.
Sustav se sastoji od više modula koji zajedno omogućuju prepoznavanje sata na slici, precizno uklanjanje pozadine i generiranje profesionalne *studio* fotografije uz zadržavanje točne geometrije originalnog sata.

## ✨ Ključne značajke

- **Precizna ekstrakcija satova**: Pomoću prilagođenog **YOLOv8** modela (treniranog na vlastitom datasetu), skripte prepoznaju oblik, brojčanik i kućište sata s viskom preciznošću.
- **Generativna AI za studijske fotografije**: Skripta implementira **Stable Diffusion XL** s **ControlNet** modulom (Canny Edge Detection). ControlNet "zaključava" linije i geometriju pravog sata, dok SDXL generira realističnu i privlačnu studijsku pozadinu / osvjetljenje.

## 📂 Struktura repozitorija

- `main.py` - Osnovna Python skripta zadužena za YOLO prepoznavanje i AI procesiranje.
- `last.pt` - *weights* YOLOv8 modela prilagođene za detekciju specifičnih dijelova satova.
- `Watch configurator.v2i.yolov8/` - Dataset korišten u treniranju detekcije.
- `SlikeSatova/` / `generated_studio_dials/` / `extracted_dials_session1/` - Direktoriji s originalnim, isječenim i AI generiranim slikama.

## 🛠️ Korištene tehnologije

**Umjetna inteligencija i obrada slike:**
- Python, OpenCV, NumPy
- Ultralytics YOLOv8 (Object Detection & Segmentation)
- PyTorch (GPU / CUDA ubrzanje)
- Hugging Face `diffusers` (Stable Diffusion XL, ControlNet, UniPCMultistepScheduler)

## ⚙️ Pokretanje projekta (Lokalno okruženje)

### 1. Pokretanje AI modula (Python)
Za uspješno prepoznavanje i generiranje slika potreban je Python i adekvatna grafička kartica za generiranje Stable Diffusion modela.

1. Unutar repozitorija stvorite virtualno Python okruženje:
   ```bash
   python -m venv venv
   ```
2. Aktivirajte okruženje:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`
3. Instalirajte ovisnosti s uključenom PyTorch podrškom:
   ```bash
   pip install -r requirements.txt
   # Za CUDA (Nvidia GPU) podršku možda ćete morati ručno instalirati torch komandom sa službene PyTorch stranice
   ```
4. Smjestite testne slike u ulazni direktorij (definiran unutar `main.py`).
5. Pokrenite obradu:
   ```bash
   python main.py
   ```
