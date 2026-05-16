# 👗 Fashion-MNIST Classification with SGD Classifier

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> Multiclass clothing classification on Fashion-MNIST using SGDClassifier — with full model evaluation, hyperparameter tuning via GridSearchCV, and error analysis.

---

## 🎯 Problem Statement

Fashion-MNIST is a drop-in replacement for the classic MNIST dataset, designed to be more challenging. It contains **70,000 grayscale images (28×28 pixels)** of clothing items across 10 categories:

| Label | Class |
|-------|-------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

The goal is to train a classifier that correctly identifies the clothing category from raw pixel values, and rigorously evaluate it using industry-standard metrics.

---

## 🏗️ Approach

### Model: SGDClassifier (Linear SVM / Logistic Regression)

Rather than jumping straight to deep learning, this project demonstrates that a well-tuned linear classifier with proper preprocessing can achieve strong results on image classification — and is significantly faster to train.

```
Raw pixels (784) → StandardScaler → SGDClassifier (OvR multiclass) → Predicted class
```

**Why SGD?**
- Scales to large datasets (online learning)
- Supports both SVM (`hinge` loss) and Logistic Regression (`log_loss`) via the `loss` parameter
- Fast to iterate on — ideal for establishing a strong baseline before moving to CNNs

### Hyperparameter Tuning: GridSearchCV

```python
param_grid = {
    "alpha": [0.0001, 0.001, 0.01],   # regularization strength
    "loss":  ["hinge", "log_loss"]     # SVM vs Logistic Regression
}
```

3-fold cross-validation across 6 combinations → best configuration selected automatically.

---

## 📊 Results

| Metric | Base SGD | Tuned SGD (GridSearchCV) |
|--------|----------|--------------------------|
| Accuracy | reported in notebook | reported in notebook |
| Macro Precision | reported in notebook | reported in notebook |
| Macro Recall | reported in notebook | reported in notebook |
| Macro F1 | reported in notebook | reported in notebook |
| 3-Fold CV Mean | reported in notebook | — |

The notebook also includes a **full classification report** per class — useful for identifying which clothing categories are hardest to distinguish (typically Shirt vs T-shirt/Pullover, which share visual features).

---

## 🔬 Evaluation Pipeline

The notebook implements a thorough evaluation workflow:

- **Confusion matrix** — heatmap showing which classes are confused with each other
- **3-fold cross-validation** — plotted per fold to check for variance
- **Precision-Recall curve** — for the binary case (class 0 vs rest) to analyze threshold trade-offs
- **ROC curve + AUC** — measuring separability for class 0
- **Error analysis** — visualizing the first 5 misclassified images with true vs predicted labels to understand failure modes
- **Mean class images** — average pixel values per class, showing the "prototype" the model must learn to separate

---

## 🛠️ Tech Stack

- **Scikit-learn** — SGDClassifier, StandardScaler, GridSearchCV, cross_val_score, cross_val_predict, all metrics
- **Pandas / NumPy** — data handling and pixel normalization
- **Matplotlib** — all visualizations (sample images, class distribution, confusion matrix, PR curve, ROC curve, error analysis)

---

## 🚀 How to Run

### Option A — Google Colab (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lchitiva/fashion-mnist-classifier/blob/main/FashionMNIST_classificator.ipynb)

The dataset is downloaded automatically via `fetch_openml` — no setup needed.

### Option B — Local

```bash
git clone https://github.com/Lchitiva/fashion-mnist-classifier.git
cd fashion-mnist-classifier
pip install scikit-learn pandas numpy matplotlib
jupyter notebook FashionMNIST_classificator.ipynb
```

---

## 📁 Project Structure

```
fashion-mnist-classifier/
├── FashionMNIST_classificator.ipynb   # Full notebook: EDA + training + evaluation + tuning
└── README.md
```

---

## 💡 Key Takeaways

1. **Linear classifiers are a strong baseline** — before reaching for neural networks, a well-tuned SGD classifier with proper normalization is worth establishing as a reference point
2. **StandardScaler is critical for pixel data** — raw pixel values (0–255) cause slow, unstable SGD convergence; scaling to zero mean and unit variance fixes this
3. **Macro-averaged metrics matter for balanced datasets** — with 10 equally-represented classes, macro F1 is the right summary metric
4. **Error analysis reveals model weaknesses** — visualizing misclassified images shows that the model struggles most with visually similar classes (shirt vs pullover), not random errors
5. **GridSearchCV automates the bias-variance trade-off** — tuning `alpha` controls regularization strength; too low = overfitting, too high = underfitting

---

## 📚 References

- [Fashion-MNIST Dataset — Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
- Xiao, H. et al. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*
- Géron, A. — *Hands-On Machine Learning*, Chapter 3 (Classification)
