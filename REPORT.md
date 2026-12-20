# Project Report — Iris Flower Classification

## 1. Project Title
**Iris Flower Classification using Machine Learning**

## 2. Internship Context
- **Internship:** QSkill Artificial Intelligence & Machine Learning Internship
- **Domain:** Artificial Intelligence & Machine Learning
- **Selected Task:** Iris Flower Classification (1 of 2 selected projects)

## 3. Objective
To build a machine learning model that predicts Iris flower species (`setosa`, `versicolor`, `virginica`) from four flower measurements.

## 4. Dataset Details
- **Dataset:** Iris Dataset (Fisher, 1936)
- **Source:** UCI Machine Learning Repository, accessed via scikit-learn `load_iris`
- **URL:** https://archive.ics.uci.edu/dataset/53/iris
- **Total rows:** 150
- **Features:** sepal_length, sepal_width, petal_length, petal_width (cm)
- **Target:** species (3 classes, 50 samples each)
- **Missing values:** none observed
- **Duplicates:** 1 duplicate row detected and removed during preprocessing (actual run)

## 5. Tools & Technologies
- Python 3.14
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- joblib
- VS Code / terminal (Windows 11)

## 6. Workflow
```mermaid
flowchart TD
    A[Load Iris Dataset] --> B[Save raw CSV]
    B --> C[EDA & Visualizations]
    C --> D[Data Cleaning]
    D --> E[Train/Test Split - Stratified 80/20]
    E --> F[Model Comparison + 5-fold CV]
    F --> G[Hyperparameter Tuning - GridSearchCV]
    G --> H[Select Best Model]
    H --> I[Evaluate on Test Set]
    I --> J[Save Model + Metrics + Plots]
    J --> K[Predict New Sample]
```

## 7. Methodology
### 7.1 Data Loading
The dataset was loaded using scikit-learn's built-in Iris loader and saved as `data/raw/iris.csv`.

### 7.2 Exploratory Data Analysis
EDA included:
- shape, missing values, duplicates, class distribution
- statistical summary
- histograms, box plots, pairplot, correlation heatmap

Generated plots are stored in `outputs/figures/`.

### 7.3 Preprocessing
- Checked missing values and duplicates.
- Removed 1 duplicate row.
- Split data into train/test using stratified split.
- **Train size:** 119, **Test size:** 30, **Random state:** 42.

### 7.4 Model Training & Comparison
Models compared (with 5-fold stratified cross-validation on training data):
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest

GridSearchCV was used for parameter tuning.

### 7.5 Evaluation Metrics
- Accuracy
- Macro F1-score
- Precision/Recall/F1 per class
- Confusion matrix

## 8. Actual Results
**Selected model:** SVM  
**Best parameters:** `{'model__C': 0.1, 'model__gamma': 'scale', 'model__kernel': 'linear'}`

### Cross-validation (5-fold, training set)
- CV Accuracy: **0.9739** (std: 0.0522)
- CV Macro F1: **0.9713** (std: 0.0574)

### Test-set results (held-out 30 samples)
- Test Accuracy: **0.9333**
- Test Macro F1: **0.9333**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| setosa | 1.00 | 1.00 | 1.00 | 10 |
| versicolor | 0.90 | 0.90 | 0.90 | 10 |
| virginica | 0.90 | 0.90 | 0.90 | 10 |
| **Overall accuracy** |  |  | **0.93** | 30 |

### Sample Prediction (actual run)
Input: `sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2`  
Predicted species: **setosa**

## 9. Result Analysis
- The model perfectly classified `setosa` on the test set.
- Minor confusion occurred between `versicolor` and `virginica`, which is expected because these two classes overlap more in feature space.
- Cross-validation score was slightly higher than test score, which is normal for a small dataset.

## 10. How to Run
```powershell
python -m pip install -r requirements.txt
python main.py
python -m src.predict --sl 5.1 --sw 3.5 --pl 1.4 --pw 0.2
```

## 11. Limitations
- Small dataset (150 rows) limits generalization claims.
- Only classic Iris classes are supported.
- No web UI/deployment in this version (CLI prediction provided).

## 12. Future Scope
- Add Streamlit web interface.
- Add explainability (SHAP/permutation importance).
- Add automated tests/CI.
- Try deployment as an API.

## 13. References
1. Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems*. Annals of Eugenics.
2. UCI Machine Learning Repository — Iris Dataset: https://archive.ics.uci.edu/dataset/53/iris
3. scikit-learn Documentation: https://scikit-learn.org/stable/
4. pandas Documentation: https://pandas.pydata.org/docs/
5. Matplotlib Documentation: https://matplotlib.org/stable/
