# Handwritten Digit & Character Recognition (Image Processing + CNN OCR)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)
![Datasets](https://img.shields.io/badge/Datasets-MNIST%20%7C%20EMNIST%20Balanced-green)

An end-to-end **image processing and deep learning OCR pipeline** for recognizing handwritten digits and alphanumeric characters from documents, scanned pages, and structured forms. Built in [`Handwritten digit.ipynb`](Handwritten%20digit.ipynb), the project pairs **classical OpenCV preprocessing and segmentation** with **dual Convolutional Neural Networks (CNNs)** trained on **MNIST** (10 digit classes) and **EMNIST Balanced** (47 alphanumeric classes).

> For an in-depth technical breakdown of layer dimensions, morphological parameters, sequence flows, and error analysis, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Table of Contents

- [Key Features](#key-features)
- [Pipeline Overview](#pipeline-overview)
- [Project Structure](#project-structure)
- [Datasets & Model Performance](#datasets--model-performance)
- [Image Processing & Segmentation Workflow](#image-processing--segmentation-workflow)
- [Getting Started](#getting-started)
- [Usage Examples](#usage-examples)
- [Output Format](#output-format)
- [Tech Stack](#tech-stack)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Key Features

- **Dual Recognition Modes (`digits` & `chars`)**:
  - `mode="digits"`: Uses a dedicated 10-class MNIST CNN (**99.33% test accuracy**).
  - `mode="chars"`: Uses a 47-class EMNIST Balanced CNN covering `0–9`, `A–Z`, and 11 lowercase letters (**88.48% test accuracy**).
- **Illumination & Shadow Normalization**: Estimates local paper background via morphological dilation and median filtering to flatten uneven lighting and shadows prior to thresholding.
- **Optional Form Grid & Border Removal**: Supports `remove_lines=True` using directional morphological openings to strip horizontal/vertical form boxes and repair intersecting strokes.
- **Intelligent Connected-Component Segmentation**:
  - Filters background noise specks (`min_area=30`).
  - Merges broken strokes and detached diacritics (such as dots on `i` and `j`).
  - Clusters characters into text lines (top-to-bottom) and reading order (left-to-right).
  - Reconstructs word spacing automatically from inter-character gaps.
- **Human-in-the-Loop Confidence Auditing**: Flags characters with prediction confidence `< 0.70` as `needs_review=True`, highlights them in red on the annotated output image, and exports all predictions to `form_output.csv`.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Input Image\n(Photo / Scan / Form)"] --> B["Preprocessing\nDenoise, Shadow Removal,\nOtsu Binarize, Line Removal"]
    B --> C["Segmentation\nConnected Components,\nStroke Merging, Line Sort"]
    C --> D["Normalization\nAspect-Preserving 24x24\nin 28x28 Canvas + Blur"]
    D --> E{"Recognition Mode"}
    E -- "digits" --> F["MNIST CNN\n(10 Classes)"]
    E -- "chars" --> G["EMNIST Balanced CNN\n(47 Classes)"]
    F --> H["Post-Processing\nSpacing, Confidence Audit,\nAnnotated Plot & CSV"]
    G --> H
```

---

## Project Structure

```text
.
├── Handwritten digit.ipynb   # Complete Colab notebook: data loading, CNN training, OpenCV pipeline & inference
├── ARCHITECTURE.md           # Detailed technical architecture, diagrams, layer specs & error analysis
└── README.md                 # Project overview, performance metrics, setup & usage documentation
```

### Notebook Breakdown ([`Handwritten digit.ipynb`](Handwritten%20digit.ipynb))

| Cells | Stage | Description |
| :--- | :--- | :--- |
| **Cell 0** | Setup & Downloads | Sets random seed (`42`), checks GPU, downloads MNIST and EMNIST datasets via `kagglehub`. |
| **Cell 1** | Data Preparation | Loads CSVs, fixes EMNIST rotated/flipped orientation via `transpose(0, 2, 1)`, normalizes pixel values to `[0, 1]`, and previews 16 EMNIST samples. |
| **Cell 2** | CNN Definition & Training | Defines `build_model()` (augmentation + two Conv/BatchNorm/Pool/Dropout blocks + Dense classifier) and trains `digit_model` and `char_model` for 7 epochs. |
| **Cell 3** | Evaluation & Diagnostics | Computes test accuracy, per-class `classification_report`, training/validation accuracy curves, and confusion matrices. |
| **Cell 4** | Image Preprocessing | Implements `preprocess(img, remove_lines=False)` for resizing, denoising, shadow flattening, Otsu binarization, and optional grid-line removal. |
| **Cell 5** | Segmentation & Resizing | Implements `segment()` (connected components, diacritic merging, line grouping) and `to_28x28()` (centered `28x28` glyph normalization). |
| **Cell 6** | End-to-End Inference | Implements `recognize()` combining preprocessing, segmentation, batch CNN inference, word spacing, visual annotation, and DataFrame generation. |
| **Cell 7** | Synthetic Page Test | Validates `recognize()` on a generated `180x900` noisy test page (`N(0, 12)` Gaussian noise) containing 8 random MNIST test digits. |
| **Cell 8** | Interactive Form Upload | Google Colab upload/download widget (`files.upload()` / `files.download()`) that processes uploaded JPG/PNG images and exports `form_output.csv`. |

---

## Datasets & Model Performance

Both datasets are fetched automatically from Kaggle using `kagglehub`:
- **MNIST** (`oddrationale/mnist-in-csv`): `60,000` training / `10,000` test images across `10` classes (`0`–`9`).
- **EMNIST Balanced** (`crawford/emnist`): `112,800` training / `18,800` test images across `47` classes (`0`–`9`, `A`–`Z`, and `a, b, d, e, f, g, h, n, q, r, t`).

### Observed Evaluation Results

| Model | Dataset | Epochs | Validation Split | Test Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `digit_model` | MNIST | 7 | 10% (`6,000` samples) | **99.33%** | `0.993` | `0.993` |
| `char_model` | EMNIST Balanced | 7 | 10% (`11,280` samples) | **88.48%** | `0.883` | `0.883` |

- **Synthetic Multi-Digit Validation (Cell 7)**: Successfully recognized all 8 digits (`91714665` -> `9 1 7 1 4 6 6 5`) under simulated Gaussian noise.
- **Common EMNIST Confusions**: Visually similar glyphs across cases and numerals—such as `0`/`O`, `1`/`I`/`L`, `9`/`q`, and `F`/`f`—account for most misclassifications in the 47-class model.

---

## Image Processing & Segmentation Workflow

1. **Resolution Normalization**: Downscales images wider than `1600` px while preserving aspect ratio.
2. **Noise Suppression**: Applies `3x3` median blur followed by `3x3` Gaussian blur.
3. **Shadow Removal**: Estimates background illumination using `15x15` dilation + `31x31` median blur and computes `255 - absdiff(denoised, background)`.
4. **Otsu Binarization**: Applies inverted Otsu thresholding (`THRESH_BINARY_INV + THRESH_OTSU`) so ink appears white (`255`) on a black (`0`) background.
5. **Line Removal (Optional)**: When `remove_lines=True`, detects long horizontal and vertical strokes with `MORPH_OPEN`, subtracts dilated lines, and closes small stroke gaps (`MORPH_CLOSE`).
6. **Component Grouping & Patch Formatting**: Extracts 8-connected components, merges vertically aligned broken parts/dots, groups into reading lines, and fits each character into a `24x24` box centered on a `28x28` canvas with subtle Gaussian smoothing (`sigma=0.6`) and min-max normalization.

---

## Getting Started

### Option 1: Run in Google Colab (Recommended)

The notebook is built natively for Google Colab (including interactive file upload/download in Cell 8):

1. Open [`Handwritten digit.ipynb`](Handwritten%20digit.ipynb) in [Google Colab](https://colab.research.google.com/).
2. *(Recommended)* Switch runtime to **GPU** (`Runtime -> Change runtime type -> T4 GPU`) to accelerate CNN training.
3. If KaggleHub prompts for credentials in your environment, uncomment `# kagglehub.login()` in Cell 0.
4. Run **Cells 0–7** sequentially to download datasets, train both CNNs, inspect evaluation reports, and run the synthetic validation test.
5. Run **Cell 8** to upload a local `.jpg` or `.png` image and download `form_output.csv`.

### Option 2: Run Locally (Jupyter / Python)

1. **Install dependencies**:
   ```bash
   pip install numpy pandas opencv-python matplotlib tensorflow scikit-learn kagglehub jupyter
   ```
2. **Launch Jupyter**:
   ```bash
   jupyter notebook "Handwritten digit.ipynb"
   ```
3. **Adapt Cell 8 for local files**: Cell 8 uses `from google.colab import files`, which only runs inside Colab. Replace Cell 8 locally with:
   ```python
   img = cv2.imread("path/to/your_image.png")
   text, table = recognize(img, mode="chars", remove_lines=False)
   table.to_csv("form_output.csv", index=False)
   ```

---

## Usage Examples

```python
# Recognize numeric-only fields (uses 99.33% accuracy MNIST model)
text, df = recognize(img, mode="digits", remove_lines=False, show=True)

# Recognize alphanumeric forms with grid boxes/borders (uses EMNIST model + line removal)
text, df = recognize(img, mode="chars", remove_lines=True, show=True)
```

### Function Parameters (`recognize`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `img` | *(required)* | Input BGR or grayscale NumPy image array (`cv2.imread` / `cv2.imdecode`). |
| `mode` | `"chars"` | `"digits"` for `0–9` (`digit_model`) or `"chars"` for 47 alphanumeric classes (`char_model`). |
| `remove_lines` | `False` | Set `True` for boxed forms or lined paper to strip long horizontal/vertical lines. |
| `show` | `True` | Displays a 3-panel Matplotlib figure (`Original`, `Binarized`, `Recognized`) and prints extracted text. |

---

## Output Format

`recognize()` returns `(result_text, dataframe)` and Cell 8 saves the table as `form_output.csv`:

| Column | Type | Description |
| :--- | :--- | :--- |
| `line` | `int` | 1-indexed detected text line number (top-to-bottom). |
| `character` | `str` | Predicted digit or character (`argmax` class). |
| `confidence` | `float` | Softmax probability of the top prediction, rounded to 3 decimal places. |
| `needs_review` | `bool` | `True` when `confidence < 0.7`, `False` otherwise. |

**Visual Diagnostics**:
- **Green bounding boxes** indicate high-confidence characters (`confidence >= 0.7`).
- **Red bounding boxes** highlight uncertain predictions (`confidence < 0.7`) for quick manual verification.

---

## Tech Stack

- **Deep Learning**: TensorFlow / Keras (`Sequential`, `Conv2D`, `BatchNormalization`, `MaxPooling2D`, `Dropout`, `Dense`, `EarlyStopping`, `ReduceLROnPlateau`)
- **Image Processing**: OpenCV (`cv2`)
- **Data & Numerics**: NumPy, Pandas
- **Evaluation & Visualization**: Scikit-learn (`confusion_matrix`, `ConfusionMatrixDisplay`, `classification_report`), Matplotlib
- **Dataset Management**: KaggleHub

---

## Limitations & Future Improvements

- **Isolated Character Assumption**: Connected-component segmentation works well for separated handwritten/printed glyphs, but cursive handwriting or touching characters merge into a single bounding box (as observed when testing cursive signature imagery).
- **No Saved Model Checkpoints Yet**: Models are trained in-memory each session; adding `model.save("digit_model.keras")` / `load_model()` would allow instant inference without retraining.
- **Notebook-Coupled Execution**: Extracting preprocessing, segmentation, and inference into standalone Python modules (and adding a CLI or FastAPI/Streamlit UI) would make the pipeline production-ready outside Colab.
- **EMNIST Accuracy Tuning**: Training `char_model` beyond 7 epochs (especially on GPU) and adding lexicon/context post-processing could reduce `0/O`, `1/I/L`, and `9/q` ambiguity.
