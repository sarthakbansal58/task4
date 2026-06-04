# Breast Cancer Classification using Logistic Regression

## Objective

The objective of this project is to implement and understand Logistic Regression for binary classification using the Breast Cancer Wisconsin Dataset. The project includes data preprocessing, exploratory data analysis, model training, evaluation using classification metrics, and ROC-AUC analysis.

---

## Dataset

The dataset contains various tumor characteristics extracted from digitized images of breast mass cell nuclei.

### Target Variable

* **diagnosis**

  * M (Malignant) → 1
  * B (Benign) → 0

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

---

## Steps Performed

### 1. Data Loading and Inspection

* Loaded dataset using Pandas.
* Checked dataset structure using:

  * `head()`
  * `info()`
  * `isnull().sum()`

### 2. Data Preprocessing

* Identified the target column (`diagnosis`) as categorical.
* Applied Label Encoding:

  * M → 1
  * B → 0

### 3. Exploratory Data Analysis (EDA)

Scatter plots were created to analyze feature relationships:

* radius_mean vs texture_mean
* radius_worst vs area_worst
* radius_mean vs area_mean
* radius_se vs texture_se
* concavity_mean vs concave points_mean
* smoothness_mean vs compactness_mean
* perimeter_worst vs area_worst

These visualizations helped identify features that exhibit better class separation.

---

## Logistic Regression Models

### Model 1: Single Feature Classification

Feature Used:

* radius_mean

Procedure:

1. Train-test split (80:20)
2. Logistic Regression training
3. Accuracy evaluation
4. Prediction on sample input

---

### Model 2: Multiple Feature Classification

Features Used:

* area_mean
* radius_mean

Procedure:

1. Train-test split (70:30)
2. Logistic Regression training
3. Accuracy evaluation
4. Prediction on sample input

---

### Model 3: Feature Combination Analysis

Features Used:

* radius_mean
* texture_mean

Procedure:

1. Train-test split (80:20)
2. Logistic Regression training
3. Accuracy evaluation
4. Prediction on sample input

---

## Model Evaluation

### Confusion Matrix

The confusion matrix was generated to evaluate classification performance.

Interpretation:

| Actual / Predicted | Benign (0)     | Malignant (1)  |
| ------------------ | -------------- | -------------- |
| Benign (0)         | True Negative  | False Positive |
| Malignant (1)      | False Negative | True Positive  |

A confusion matrix visualization was also plotted using:

```python
ConfusionMatrixDisplay.from_predictions()
```

### Precision

Measures how many predicted positive cases are actually positive.

Formula:

Precision = TP / (TP + FP)

### Recall

Measures how many actual positive cases were correctly identified.

Formula:

Recall = TP / (TP + FN)

### F1 Score

Harmonic mean of Precision and Recall.

Formula:

F1 = 2 × (Precision × Recall) / (Precision + Recall)

---

## ROC Curve and AUC

### ROC Curve

The Receiver Operating Characteristic (ROC) Curve was plotted using predicted probabilities.

The ROC Curve compares:

* True Positive Rate (Recall)
* False Positive Rate

### ROC-AUC Score

Area Under the Curve (AUC) provides an overall measure of classification performance.

Interpretation:

* AUC = 1.0 → Perfect classifier
* AUC > 0.9 → Excellent classifier
* AUC > 0.8 → Good classifier
* AUC = 0.5 → Random guessing

---

## Results

The Logistic Regression model achieved strong classification performance on the Breast Cancer dataset.

Key observations:

* radius_mean and area_mean provide useful information for classification.
* Certain feature combinations show clear separation between malignant and benign tumors.
* Logistic Regression performs well for this binary classification problem.
* ROC-AUC score indicates good discriminative ability.
* Precision and Recall metrics provide deeper insight beyond accuracy.

---

## Conclusion

This project demonstrates the complete workflow of a Logistic Regression classification problem:

* Data preprocessing
* Label encoding
* Exploratory Data Analysis
* Model training
* Prediction
* Confusion Matrix evaluation
* Precision, Recall, and F1 Score analysis
* ROC Curve and AUC evaluation

The Breast Cancer Wisconsin Dataset is well-suited for Logistic Regression and achieves high classification performance with carefully selected features.

---

## Author

Sarthak Bansal

Internship Task: Logistic Regression Classification
