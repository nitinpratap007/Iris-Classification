# Project 1 — Iris Flower Classification

## Overview
This project builds a machine learning classifier that predicts the species of an Iris flower based on four measurements:
- sepal length (cm)
- sepal width (cm)
- petal length (cm)
- petal width (cm)

Target classes:
- `setosa`
- `versicolor`
- `virginica`

This project was built as part of the **QSkill AI & ML Internship** (Task option: Iris Flower Classification).

## Problem Statement
Given flower measurements, predict the correct Iris species. This is a supervised multiclass classification problem.

## Dataset
- **Name:** Iris Dataset (Fisher, 1936)
- **Source:** UCI Machine Learning Repository (accessed via scikit-learn `load_iris`)
- **UCI reference:** https://archive.ics.uci.edu/dataset/53/iris
- **Rows:** 150
- **Features:** 4 numeric features + species label
- **Classes:** 3 (balanced: 50 samples each)

The script saves a local CSV copy to `data/raw/iris.csv` for transparency.

## Project Structure
```text
Project-1-Iris-Classification/
├── data/
│   ├── raw/                # iris.csv (saved dataset copy)
│   └── processed/          # train.csv, test.csv
├── models/
│   └── iris_best_model.joblib
├── outputs/
│   ├── figures/            # EDA + evaluation plots
│   └── metrics/            # metrics.json, model_comparison.csv
├── src/
│   ├── config.py           # paths and constants
│   ├── data_loader.py      # dataset loading/saving
│   ├── eda.py              # exploratory data analysis + plots
│   ├── preprocess.py       # cleaning + train/test split
│   ├── train_model.py      # model comparison, CV, tuning, saving
│   ├── evaluate_model.py   # evaluation + confusion matrix
│   └── predict.py          # CLI prediction
├── main.py                 # runs full pipeline
├── requirements.txt
├── REPORT.md
└── .gitignore
```

## Setup (Windows 11 / VS Code)
```powershell
python -m pip install -r requirements.txt
```

## How to Run
```powershell
python main.py
python -m src.predict --sl 5.1 --sw 3.5 --pl 1.4 --pw 0.2
python -m src.predict
```

## Actual Results (from local run)
- **Selected model:** SVM (`C=0.1`, `kernel=linear`, `gamma=scale`)
- **CV accuracy (5-fold, train):** 0.9739
- **Test accuracy:** 0.9333
- **Test macro F1:** 0.9333

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| setosa | 1.00 | 1.00 | 1.00 | 10 |
| versicolor | 0.90 | 0.90 | 0.90 | 10 |
| virginica | 0.90 | 0.90 | 0.90 | 10 |

Sample prediction: `sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2` -> **setosa**

## References
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems.
- UCI Iris Dataset: https://archive.ics.uci.edu/dataset/53/iris
- scikit-learn documentation: https://scikit-learn.org/
