# ?? Diabetes Prediction � Deep Neural Network

> **Binary classification** of the Pima Indians Diabetes dataset using a feedforward neural network (TensorFlow / Keras).

---

## Overview

|                   |                                                                |
| ----------------- | -------------------------------------------------------------- |
| **Dataset**       | Pima Indians Diabetes � UCI ML Repository                      |
| **Samples**       | 768 patients � 8 clinical features                             |
| **Task**          | Predict `Outcome`: `1` = Diabetic � `0` = Non-diabetic         |
| **Model**         | Sequential Dense 128?64?32?16?1 with ELU + BatchNorm + Dropout |
| **Best accuracy** | **74.68 %** � ROC AUC **0.829**                                |

---

## Dataset Features

| #   | Feature                    | Description                            |
| --- | -------------------------- | -------------------------------------- |
| 1   | `Pregnancies`              | Number of times pregnant               |
| 2   | `Glucose`                  | Plasma glucose (2-h oral glucose test) |
| 3   | `BloodPressure`            | Diastolic blood pressure (mm Hg)       |
| 4   | `SkinThickness`            | Triceps skin-fold thickness (mm)       |
| 5   | `Insulin`                  | 2-hour serum insulin (�U/mL)           |
| 6   | `BMI`                      | Body mass index (kg/m�)                |
| 7   | `DiabetesPedigreeFunction` | Genetic diabetes risk score            |
| 8   | `Age`                      | Age (years)                            |

**Challenges addressed:**

- Class imbalance (~65 % healthy / ~35 % diabetic) ? handled with balanced class weights
- Impossible zero values in 5 columns ? replaced with column medians

---

## Pipeline

```
Raw CSV  ?  Clean zeros  ?  Median imputation  ?  StandardScaler
    ?  Train/Test split (80/20, stratified)
    ?  Sequential neural network
    ?  EarlyStopping + ReduceLROnPlateau
    ?  Evaluate: Accuracy � F1 � AUC � Confusion Matrix
```

---

## Model Architecture

```
Input(8)
  +- Dense(128) ? BatchNorm ? ELU ? Dropout(0.40)
  +- Dense(64)  ? BatchNorm ? ELU ? Dropout(0.30)
  +- Dense(32)  ? BatchNorm ? ELU ? Dropout(0.20)
  +- Dense(16)  ? BatchNorm ? ELU
  +- Dense(1, sigmoid)  ?  P(diabetic)
```

**Why these choices?**

| Component            | Reason                                                                     |
| -------------------- | -------------------------------------------------------------------------- |
| ELU activation       | Smooth negative region keeps average activation near zero, speeds learning |
| BatchNormalization   | Reduces internal covariate shift; allows higher learning rate              |
| Dropout (40?30?20 %) | Heavier regularization at wider layers, lighter near the bottleneck        |
| Class weights        | Penalises missing a diabetic patient more than a false positive            |

---

## Training Setup

| Hyperparameter | Value                                                     |
| -------------- | --------------------------------------------------------- |
| Optimizer      | Adam (lr = 0.001)                                         |
| Loss           | Binary cross-entropy                                      |
| Batch size     | 16                                                        |
| Max epochs     | 300                                                       |
| Early stopping | patience = 20, monitors `val_loss`, restores best weights |
| LR schedule    | ReduceLROnPlateau � factor 0.5 � patience 8 � min lr 1e-6 |
| Random seed    | 42                                                        |

---

## Results

### Key Metrics

| Metric              | Value       |
| ------------------- | ----------- |
| Test Accuracy       | **74.68 %** |
| Test Loss           | 0.5018      |
| ROC AUC             | **0.829**   |
| Epochs (early stop) | 54 / 300    |

### Classification Report � 154 test samples

| Class            | Precision | Recall   | F1       | Support |
| ---------------- | --------- | -------- | -------- | ------- |
| Non-diabetic (0) | 0.84      | 0.76     | 0.80     | 100     |
| Diabetic (1)     | 0.62      | 0.72     | 0.67     | 54      |
| **Weighted avg** | **0.76**  | **0.75** | **0.75** | 154     |

**Key takeaways:**

- Diabetic recall = **72 %** � 39 of 54 diabetic patients correctly flagged
- Non-diabetic precision = **84 %** � very low false-alarm rate
- AUC of **0.829** � strong ranking across all decision thresholds

### Output Files

| File                           | Description                                   |
| ------------------------------ | --------------------------------------------- |
| `results/metrics_summary.txt`  | Full scalar metrics and classification report |
| `results/training_curves.png`  | Loss and accuracy per epoch                   |
| `results/confusion_matrix.png` | Confusion matrix heatmap                      |
| `results/roc_curve.png`        | ROC curve with AUC                            |

---

## Project Structure

```
neural-network-diabetes/
+-- pima_diabetes_nn.ipynb   ? main notebook
+-- README.md
+-- diabetes.csv             ? optional local data copy
+-- results/
    +-- metrics_summary.txt
    +-- training_curves.png
    +-- confusion_matrix.png
    +-- roc_curve.png
```

---

## Requirements & Setup

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

**Python = 3.9 � TensorFlow = 2.12** recommended.

Open `pima_diabetes_nn.ipynb` in VS Code or JupyterLab and run all cells � the dataset is fetched automatically from GitHub and all result files are saved to `results/`.

---

## References

- Smith et al. (1988). _Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus._ Proc. Symposium on Computer Applications and Medical Care.
- UCI ML Repository � [Pima Indians Diabetes Database](https://archive.ics.uci.edu/ml/datasets/diabetes)
