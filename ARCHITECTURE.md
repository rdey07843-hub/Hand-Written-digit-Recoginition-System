# System Architecture

This document provides a technical breakdown of the **Handwritten Digit & Character Recognition (OCR) Pipeline** implemented in [`Handwritten digit.ipynb`](Handwritten%20digit.ipynb). The system combines **classical computer vision** (OpenCV morphological filtering, illumination normalization, Otsu binarization, and connected-component layout analysis) with **deep learning** (dual TensorFlow/Keras Convolutional Neural Networks trained on MNIST and EMNIST Balanced).

---

## 1. Architectural Overview

The project is structured as a single-notebook end-to-end pipeline designed for Google Colab execution, organized into three primary subsystems:

1. **Data Acquisition & Training Pipeline (Cells 0–3)**: Downloads MNIST and EMNIST Balanced datasets via KaggleHub, applies orientation normalization, trains two specialized CNN classifiers (`digit_model` and `char_model`), and evaluates them with confusion matrices and per-class classification reports.
2. **Classical Image Processing & Segmentation Engine (Cells 4–5)**: Cleans real-world document/form images, removes uneven shadows and optional grid lines, extracts individual glyph bounding boxes via connected components, merges split character strokes, groups boxes into reading-order lines, and normalizes each crop into a `28x28` grayscale tensor.
3. **Inference, Auditing & Export Layer (Cells 6–8)**: Routes segmented glyphs to either the 10-class digit model or 47-class character model, reconstructs spaces and line breaks, flags low-confidence predictions (`< 0.70`) for human review, renders annotated visual diagnostics, and exports structured results to `form_output.csv`.

### End-to-End System Diagram

```mermaid
flowchart TB
    subgraph DataLayer["1. Data Ingestion & Preprocessing (Cells 0-1)"]
        K1["KaggleHub: oddrationale/mnist-in-csv"] --> L1["load_csv(header=0)"]
        K2["KaggleHub: crawford/emnist"] --> L2["load_csv(header=None, transpose=True)"]
        K2 --> MAP["emnist-balanced-mapping.txt (47 ASCII labels)"]
        L1 --> DSET["MNIST: 60k Train / 10k Test (28x28x1)"]
        L2 --> ESET["EMNIST Balanced: 112.8k Train / 18.8k Test (28x28x1)"]
    end

    subgraph TrainLayer["2. Dual CNN Training & Evaluation (Cells 2-3)"]
        DSET --> T1["train(digit_model, epochs=7)"]
        ESET --> T2["train(char_model, epochs=7)"]
        T1 --> M1["digit_model (10 classes, 99.33% test acc)"]
        T2 --> M2["char_model (47 classes, 88.48% test acc)"]
        M1 --> EVAL["sklearn classification_report + ConfusionMatrixDisplay"]
        M2 --> EVAL
    end

    subgraph CVLayer["3. Classical Image Processing & Segmentation (Cells 4-5)"]
        RAW["Input Image (Uploaded Form / Synthetic Page)"] --> PRE["preprocess(img, remove_lines)"]
        PRE --> SEG["segment(binary, min_area=30)"]
        SEG --> NORM["to_28x28(binary, box) batch"]
    end

    subgraph InferLayer["4. Recognition, Audit & Export (Cells 6-8)"]
        NORM --> ROUTE{"mode == 'digits'?"}
        ROUTE -- Yes --> M1
        ROUTE -- No --> M2
        M1 --> POST["Space Insertion + Confidence Audit (< 0.7)"]
        M2 --> POST
        MAP --> POST
        POST --> VIS["3-Panel Plot: Original / Binarized / Annotated"]
        POST --> DF["Pandas DataFrame + form_output.csv"]
    end
```

---

## 2. Notebook Module & Cell Map

Because all code currently resides in [`Handwritten digit.ipynb`](Handwritten%20digit.ipynb), each cell corresponds to a distinct architectural responsibility:

| Cell | Subsystem | Key Symbols / Functions | Responsibility |
| :--- | :--- | :--- | :--- |
| **Cell 0** | Environment & Ingestion | `find_file()` | Sets seed (`42`), checks GPU availability, downloads MNIST & EMNIST via `kagglehub`. |
| **Cell 1** | Data Loader | `load_csv()`, `char_labels`, `digit_labels` | Parses CSVs, transposes EMNIST orientation, normalizes to `[0, 1]`, plots 16 EMNIST samples. |
| **Cell 2** | Model Factory & Trainer | `build_model()`, `train()`, `digit_model`, `char_model` | Builds augmented 2-block CNNs and trains 10-class and 47-class models (`validation_split=0.1`). |
| **Cell 3** | Evaluation Suite | `eval_targets` | Runs test-set inference, prints `classification_report`, plots accuracy curves & confusion matrices. |
| **Cell 4** | Image Preprocessing | `preprocess()` | Resizing, median/Gaussian denoising, shadow flattening, Otsu binarization, optional grid removal. |
| **Cell 5** | Segmentation & Normalization | `segment()`, `to_28x28()` | 8-connected components, diacritic/stroke merging, line sorting, `28x28` aspect-preserving padding. |
| **Cell 6** | Inference & Auditing | `recognize()` | Model routing, batch prediction, word spacing, confidence flagging (`< 0.7`), visual overlay. |
| **Cell 7** | Synthetic Benchmark | `picks`, `page` | Generates noisy `180x900` 8-digit synthetic page (`N(0, 12)` noise) and validates `recognize()`. |
| **Cell 8** | Interactive I/O | `files.upload()`, `files.download()` | Google Colab upload/download handler exporting predictions to `form_output.csv`. |

> **Implementation Note:** Cell 1 contains duplicated import and `kagglehub.dataset_download` statements at the bottom of the cell (mirroring Cell 0), and Cell 8 relies directly on `google.colab.files` for interactive browser I/O.

---

## 3. Data Architecture

### 3.1 Datasets & Label Mappings

| Property | MNIST (`oddrationale/mnist-in-csv`) | EMNIST Balanced (`crawford/emnist`) |
| :--- | :--- | :--- |
| **Training Samples** | `60,000` (54,000 train / 6,000 val) | `112,800` (101,520 train / 11,280 val) |
| **Test Samples** | `10,000` | `18,800` (400 per class) |
| **Number of Classes** | `10` (`0`–`9`) | `47` (`0`–`9`, `A`–`Z`, 11 lowercase: `a,b,d,e,f,g,h,n,q,r,t`) |
| **Raw CSV Format** | Header row present (`header=0`), label in col `0` | No header (`header=None`), label in col `0` |
| **Orientation Fix** | None required | `X.transpose(0, 2, 1)` to correct rotated/flipped storage |
| **Tensor Shape & Dtype** | `(N, 28, 28, 1)`, `float32` scaled to `[0.0, 1.0]` | `(N, 28, 28, 1)`, `float32` scaled to `[0.0, 1.0]` |

### 3.2 Label Resolution
- **Digit labels (`digit_labels`)**: Direct integer-to-string dictionary `{0: "0", ..., 9: "9"}`.
- **Character labels (`char_labels`)**: Constructed from `emnist-balanced-mapping.txt`, mapping class indices `0–46` to ASCII characters via `chr(int(v))`.

---

## 4. Deep Learning Model Architecture

Both `digit_model` and `char_model` share an identical convolutional backbone created by `build_model(num_classes)`, differing only in the final softmax dimensionality (`10` vs. `47`).

### 4.1 Layer Topology & Tensor Progression

```mermaid
flowchart LR
    IN["Input\n(28, 28, 1)"] --> AUG["Training Augmentation\nRot ±0.03 | Trans ±0.08 | Zoom ±0.10"]
    AUG --> C1["Conv2D (32, 3x3, same, ReLU)\n+ BatchNorm\n+ Conv2D (32, 3x3, same, ReLU)"]
    C1 --> P1["MaxPooling2D (2x2)\n+ Dropout (0.25)\nOutput: (14, 14, 32)"]
    P1 --> C2["Conv2D (64, 3x3, same, ReLU)\n+ BatchNorm\n+ Conv2D (64, 3x3, same, ReLU)"]
    C2 --> P2["MaxPooling2D (2x2)\n+ Dropout (0.25)\nOutput: (7, 7, 64)"]
    P2 --> FL["Flatten\n(3,136 features)"]
    FL --> D1["Dense (256, ReLU)\n+ BatchNorm\n+ Dropout (0.40)"]
    D1 --> OUT["Dense (num_classes, Softmax)\n10 (MNIST) or 47 (EMNIST)"]
```

### 4.2 Design Choices & Training Strategy

- **In-Model Augmentation**: `RandomRotation(0.03)`, `RandomTranslation(0.08, 0.08)`, and `RandomZoom(0.1)` use `fill_mode="constant"` (zero-padding, matching the black background of normalized glyphs). These layers are active only during training (`training=True`) and act as identity transforms during inference.
- **Double-Conv Blocks + BatchNorm**: Stacking two `3x3` convolutions per spatial resolution increases effective receptive field (`5x5`) with fewer parameters while `BatchNormalization` stabilizes feature distributions before pooling.
- **Regularization**: Spatial dropout (`0.25`) after each pooling stage and heavier dense dropout (`0.40`) before the output layer mitigate overfitting.
- **Optimization & Callbacks**:
  - Optimizer: `Adam` (initial LR `0.001`), Loss: `sparse_categorical_crossentropy`, Batch Size: `128`, Epochs: `7`.
  - Pre-split Shuffling: `np.random.permutation(len(X))` ensures the `validation_split=0.1` slice is class-balanced even if raw CSV rows are ordered.
  - `EarlyStopping(patience=4, restore_best_weights=True)` retains the best validation checkpoint.
  - `ReduceLROnPlateau(patience=2, factor=0.5)` halves the learning rate when validation loss stalls (observed triggering at Epoch 6 on MNIST, dropping LR from `1e-3` to `5e-4`).

---

## 5. Classical Image Processing & Segmentation Subsystem

Real-world scanned documents and photographed forms differ significantly from centered `28x28` dataset samples: they contain uneven lighting, paper shadows, sensor noise, variable resolution, and optional printed form borders. Cells 4 and 5 bridge this domain gap.

### 5.1 Preprocessing Pipeline (`preprocess`)

```mermaid
flowchart LR
    A["Input BGR / Grayscale"] --> B{"Width > 1600 px?"}
    B -- Yes --> C["Resize to width=1600 (INTER_AREA)"]
    B -- No --> D["Keep Dimensions"]
    C --> E["MedianBlur(3) + GaussianBlur(3x3)"]
    D --> E
    E --> F["Background Estimation:\nDilate(15x15) -> MedianBlur(31)"]
    F --> G["Shadow Flattening:\n255 - absdiff(denoised, background)"]
    G --> H["Otsu Thresholding\n(BINARY_INV + OTSU)\nText=255, Bg=0"]
    H --> I{"remove_lines == True?"}
    I -- Yes --> J["Morphological Open (H & V kernels)\n-> Subtract Dilated Lines\n-> Morph Close(3x3)"]
    I -- No --> K["Return (gray, binary)"]
    J --> K
```

Key image processing mechanisms:
1. **Aspect-Preserving Downscale**: Caps image width at `1600` px (`cv2.INTER_AREA`) to normalize kernel scales and bounding-box area thresholds across high-resolution photos.
2. **Two-Stage Denoising**: A `3x3` median filter removes salt-and-pepper speckle without heavily blunting edges, followed by a `3x3` Gaussian blur to suppress high-frequency paper texture.
3. **Morphological Illumination Normalization**: Dilating with a `15x15` kernel erases dark ink strokes while preserving paper brightness; applying a `31x31` median filter produces a smooth local background map. Taking `255 - absdiff(denoised, background)` subtracts shadows and lighting gradients so global thresholding works reliably.
4. **Polarity Inversion via Otsu**: `cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU` automatically computes an optimal threshold and produces white foreground (`255`) on a black background (`0`), matching MNIST/EMNIST polarity.
5. **Optional Form Grid Removal (`remove_lines=True`)**: Extracts long horizontal `(length, 1)` and vertical `(1, length)` structures where `length = max(40, width // 15)`, dilates detected lines with a `3x3` kernel, subtracts them from the binary mask, and applies morphological closing (`3x3`) to mend character strokes sliced by grid intersections.

### 5.2 Segmentation & Normalization (`segment` & `to_28x28`)

1. **Connected-Component Extraction**: `cv2.connectedComponentsWithStats(..., connectivity=8)` extracts bounding boxes `(x, y, w, h)` with pixel area `>= min_area` (`30`).
2. **Broken-Stroke & Diacritic Merging**: Iteratively merges bounding-box pairs `(b1, b2)` whenever:
   - Horizontal overlap `x_overlap > 0.5 * min(w1, w2)`, and
   - Vertical gap `y_gap < 0.35 * med_h` (where `med_h` is median component height).
   This reattaches dots on lowercase `i`/`j` or horizontally fractured strokes.
3. **Speckle Pruning**: Discards remaining fragments with height `<= 0.3 * med_h`.
4. **Line Clustering & Reading Order**: Sorts boxes by vertical center `cy = y + h / 2`, groups boxes into the current text line if `|cy - mean_line_cy| < 0.6 * med_h`, and sorts each line left-to-right by `x`.
5. **Dataset-Aligned Patch Normalization (`to_28x28`)**:
   - Scales the cropped glyph (`binary[y:y+h, x:x+w]`) so `max(w, h) == 24` px (`cv2.INTER_AREA`), preserving aspect ratio.
   - Centers the scaled glyph inside a `28x28` zero-padded canvas (minimum 2 px margin, mimicking MNIST's `20x20`/`24x24` centering).
   - Applies `cv2.GaussianBlur(canvas, (3, 3), 0.6)` to match MNIST/EMNIST anti-aliased stroke edges, stretches contrast via `cv2.NORM_MINMAX`, and scales to `float32` `[0.0, 1.0]`.

---

## 6. Inference, Post-Processing & Audit Flow (`recognize`)

```mermaid
sequenceDiagram
    participant Caller as User / Cell 7-8
    participant Rec as recognize()
    participant CV as preprocess() + segment() + to_28x28()
    participant CNN as digit_model / char_model

    Caller->>Rec: recognize(img, mode, remove_lines, show)
    Rec->>CV: preprocess(img, remove_lines)
    CV-->>Rec: gray, binary
    Rec->>CV: segment(binary)
    CV-->>Rec: lines (grouped & sorted boxes)
    alt No components found
        Rec-->>Caller: "", empty DataFrame
    else Characters detected
        Rec->>CV: batch = [to_28x28(binary, b) for b in boxes]
        Rec->>CNN: model.predict(batch)
        CNN-->>Rec: softmax probability matrix (N x C)
        Rec->>Rec: Decode argmax + insert spaces (gap > 0.8 * med_w)
        Rec->>Rec: Flag needs_review = (conf < 0.7)
        Rec->>Rec: Draw green (>=0.7) / red (<0.7) bounding boxes
        Rec-->>Caller: recognized_text, DataFrame(line, character, confidence, needs_review)
    end
```

- **Word Spacing Heuristic**: Within each line, if the horizontal gap `x - prev_end` between adjacent glyphs exceeds `0.8 * med_w` (where `med_w` is the median character box width across the page), a space `" "` is inserted.
- **Human-in-the-Loop Confidence Threshold**: Any character whose top softmax probability is `< 0.70` is flagged `needs_review = True` in the output DataFrame and drawn with a red bounding box `(220, 0, 0)` instead of green `(0, 160, 0)` in the annotated visualization.

---

## 7. Observed Performance & Error Analysis

Evaluated in Cell 3 on held-out test sets (CPU execution):

| Model | Dataset | Test Samples | Classes | Test Accuracy | Macro Avg F1 | Weighted Avg F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `digit_model` | MNIST | 10,000 | 10 | **99.33%** | `0.993` | `0.993` |
| `char_model` | EMNIST Balanced | 18,800 | 47 | **88.48%** | `0.883` | `0.883` |

### Key Error Patterns Observed in Classification Reports
- **MNIST (`digit_model`)**: Uniformly high F1 (`0.989`–`0.998`) across all 10 digits; lowest F1 is `8` (`0.989`) and `9` (`0.990`).
- **EMNIST Balanced (`char_model`)**: High accuracy on structurally distinct characters (`3`: `0.989`, `E`: `0.987`, `X`: `0.985`, `W`: `0.983`, `7`: `0.981`), while accuracy drops on visually ambiguous cross-case/alphanumeric pairs:
  - `L` (`0.510` F1) vs. `1` (`0.592` F1) vs. `I` (`0.665` F1)
  - `f` (`0.597` F1) vs. `F` (`0.696` F1)
  - `O` (`0.611` F1) vs. `0` (`0.700` F1)
  - `q` (`0.630` F1) vs. `9` (`0.719` F1)
  - `g` (`0.685` F1)
- **Synthetic Page Validation (Cell 7)**: On a synthetic `180x900` noisy page (`N(0, 12)` Gaussian noise) containing 8 random MNIST test digits (`91714665`), `recognize(..., mode="digits")` achieved **8/8 exact recognition** (`9 1 7 1 4 6 6 5`).
- **Real-World Signature/Cursive Upload (Cell 8)**: Tested on a cursive autograph/signature JPG (`mode="chars"`), where connected cursive strokes merged into a single connected component and yielded a low-confidence prediction (`a`, confidence `0.606`, `needs_review=True`), illustrating the boundary condition of connected-component segmentation on non-isolated cursive script.

---

## 8. Architectural Constraints & Extension Roadmap

| Area | Current Constraint | Recommended Evolution |
| :--- | :--- | :--- |
| **Segmentation Scope** | 8-connected components assume isolated/printed or cleanly spaced characters; cursive or touching characters merge into one box. | Add vertical projection profile splitting for touching glyphs, or adopt a sequence model (CRNN + CTC) / text detector (CRAFT/DBNet). |
| **Model Persistence** | Weights live only in notebook memory; models retrain from scratch per session. | Save/load trained artifacts (`digit_model.keras`, `char_model.keras`) and label maps so inference skips training. |
| **Runtime Coupling** | Cell 8 uses `google.colab.files` for upload/download; Cell 1 duplicates Cell 0 imports. | Refactor core logic into modular Python files (`src/preprocess.py`, `src/segment.py`, `src/model.py`, `cli.py`) for local/API deployment. |
| **EMNIST Ambiguity** | `char_model` uses only 7 epochs and struggles on `0/O`, `1/I/L`, `9/q`. | Train longer with `epochs=15–20` on GPU, add context/lexicon post-processing, or merge/contextualize homoglyphs. |
