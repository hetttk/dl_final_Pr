<div align="center">

# 🧠 Deep Learning Practical Exam: Set B

### Five hands-on projects covering ANN, OpenCV, CNN, LSTM and Transformers in a single notebook

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-FFD21E?logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

[Overview](#-overview) • [Results](#-results-at-a-glance) • [Projects](#-the-five-projects) • [Setup](#-getting-started) • [Structure](#-project-structure) • [Learnings](#-key-learnings)

</div>

---

## 📌 Overview

This repository contains my final deep learning practical exam (**Set B**), implemented in one Jupyter notebook, `finalDL.ipynb`. Each step loads data, builds a model or pipeline, evaluates it, saves the output and ends with a short written reflection.

> The goal is not state-of-the-art accuracy. It is **clean, working code that I can explain**.

| Step | Topic | Dataset |
|:----:|-------|---------|
| 1 | 🧮 ANN | Breast Cancer Wisconsin (Diagnostic), from scikit-learn |
| 2 | 👁️ OpenCV | 5 images, each with one clear main object |
| 3 | 🖼️ CNN | Fashion-MNIST (20,000 train / 4,000 test subset) |
| 4 | 📝 RNN (LSTM) | IMDB movie reviews (10,000 train / 5,000 test subset) |
| 5 | 🤖 Transformers | 20 product reviews + 5 NER sentences written by me |
| 6 | 📊 Comparison | Results table, written reflection and summary report |

---

## 🏆 Results at a Glance

| Model | Task | Test Accuracy | Parameters |
|-------|------|:-------------:|:----------:|
| **ANN** | Tumour classification (malignant vs benign) | **95.61%** | 1,537 |
| **CNN** | Clothing classification (10 classes) | **88.05%** | 225,034 |
| **LSTM** | Movie review sentiment | **81.56%** | 328,353 |
| SimpleRNN *(bonus)* | Movie review sentiment | 74.76% | 322,113 |

**Highlights**
- 🩺 The ANN catches **97.6%** of malignant tumours (malignant-class recall), the metric that matters most in screening.
- 👕 The CNN's most confused classes are **T-shirt/top** and **Shirt**, which look alike at 28×28 pixels.
- 🔁 The LSTM beats SimpleRNN by about **7 points** (81.6% vs 74.8%), consistent with the vanishing-gradient explanation.

---

## 🔬 The Five Projects

### 1️⃣ ANN: Breast Cancer Diagnosis
- **Data:** 569 patients, 30 numeric features. Class split is 212 malignant and 357 benign, and no resampling was needed.
- **Preprocessing:** stratified 80/20 split and `StandardScaler`.
- **Architecture:** `Dense(32, ReLU) → Dropout(0.3) → Dense(16, ReLU) → Dense(1, Sigmoid)`
- **Training:** Adam, binary cross-entropy, 40 epochs, batch size 16.

| Accuracy | Precision | Recall | F1 | Malignant Recall |
|:--------:|:---------:|:------:|:--:|:----------------:|
| 95.61% | 98.55% | 94.44% | 96.45% | 97.62% |

### 2️⃣ OpenCV: Image Preprocessing Pipeline
A five-image pipeline: **resize (200×200) → grayscale → median blur → Otsu threshold → largest contour**.
- Automatically switches to `THRESH_BINARY_INV` when the first contour is the whole image border.
- Extras on the flower image: BGR colour histogram, horizontal flip and 45° rotation (data augmentation).
- Produces a **5×5 summary grid** of all images across all stages.
- Works best on plain backgrounds. Cluttered backgrounds (cup, rocket) need a different threshold or a colour mask.

### 3️⃣ CNN: Fashion-MNIST
- **Architecture:** `Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dropout(0.3) → Dense(10, Softmax)`
- **Shape flow (verified by hand):** `28 → 26 → 13 → 11 → 5` → flatten to 1,600.
- **Training:** Adam, sparse categorical cross-entropy, 8 epochs, batch size 64.
- **Result:** 88.05% test accuracy with 478 mistakes out of 4,000 images. Best classes are Trouser, Bag and Sandal. Weakest is Shirt (F1 0.64).

### 4️⃣ RNN: IMDB Sentiment with LSTM
- **Pipeline:** top 10,000 words, `pad_sequences(maxlen=100)`, then `Embedding(10000, 32) → LSTM(32) → Dense(1, Sigmoid)`.
- **Result:** 81.56% test accuracy (negative F1 0.81, positive F1 0.82).
- **Bonus:** LSTM vs SimpleRNN comparison on parameters, training time and accuracy.

| Model | Parameters | Train Time | Val Acc | Test Acc |
|-------|:----------:|:----------:|:-------:|:--------:|
| LSTM(32) | 328,353 | 16 s | 82.15% | **81.56%** |
| SimpleRNN(32) | 322,113 | 10 s | 76.45% | 74.76% |

### 5️⃣ Transformers: Hugging Face Pipelines
No training is needed here. The step uses pre-trained models for inference:

| Task | Model |
|------|-------|
| Sentiment analysis | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Tokenization | `distilbert-base-uncased` |
| Named Entity Recognition | `dslim/bert-base-NER` |

The step covers 20 hand-written product reviews (8 positive, 8 negative, 4 mixed), word-piece tokenization examples, 5 NER sentences with Indian names and places, and 3 Hinglish reviews to probe the model's limits on code-mixed text.

> ℹ️ Re-run the Step 5 cells with internet access (the first run downloads the models) to generate the sentiment and NER results.

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/hetttk/dl_final_Pr.git
cd dl_final_Pr

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python tensorflow transformers torch jupyter

# 4. Launch the notebook
jupyter notebook finalDL.ipynb
```

**Notes**
- Run the cells top to bottom, because later steps reuse the `R` (results) and `T` (timing) dictionaries.
- Step 2 expects five images in an `images/` folder: `coffee_cup.jpg`, `flower.jpg`, `horse.jpg`, `coin.jpg`, `rocket.jpg`. Replace them with your own photos if you like.
- Step 5 needs internet the first time to download the Hugging Face models.
- A GPU is not required. The whole notebook runs on a normal laptop CPU.

---

## 📁 Project Structure

```
dl_final_Pr/
├── finalDL.ipynb              # Main notebook (Steps 1-6)
├── images/                    # 5 input images for the OpenCV step
├── outputs/                   # Generated plots, processed images, results CSV/JSON
├── ann_cancer_model.h5        # Saved ANN        (~50 KB)
├── cnn_fashion_model.h5       # Saved CNN        (~2.6 MB)
├── rnn_imdb_model.h5          # Saved LSTM       (~3.8 MB)
├── summary_report.md          # Auto-generated written summary
└── README.md
```

The notebook creates the `outputs/` folder, the three `.h5` models and `summary_report.md` when you run it.

---

## 💡 Key Learnings

- **Dropout** randomly switches off neurons during training to reduce overfitting. It is disabled at prediction time.
- **Conv + Pooling** extract local patterns with shared weights, which is why a CNN needs far fewer parameters than a plain ANN on images.
- **Embeddings** turn words into small, learned vectors, which beats sparse one-hot encoding. **Padding** makes all sequences the same length.
- **LSTM gates** let gradients flow over longer sequences than a SimpleRNN can handle.
- **Pre-trained Transformers** give strong results with no training, but have limits on Hinglish and slang. A multilingual model such as XLM-RoBERTa would suit Indian customers better.

---

## 👤 Author

**hetttk** · [GitHub](https://github.com/hetttk)

<div align="center">

⭐ If you found this project useful, consider giving it a star! ⭐

</div>
