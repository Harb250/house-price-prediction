# 🏠 House Price Prediction — End-to-End ML Project

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)](https://scikit-learn.org)

> A complete machine learning project that predicts house prices using 
> Ridge Regression, deployed with a FastAPI backend and interactive web frontend.

---

## 🎯 Project Overview

This project demonstrates the full ML engineering pipeline — from raw data 
to a deployed, interactive prediction application.

**Problem type:** Regression  
**Dataset:** Ames, Iowa Housing Dataset (1,460 houses, 79 features)  
**Best model:** Ridge Regression (R² = 0.928, MAE = $14,009)

---

## 🏗️ Architecture
User Interface (frontend.html)
↓ HTTP POST /predict
FastAPI Backend (src/app.py)
↓ loads
Ridge Regression Pipeline (models/ridge_model.pkl)
↓ trained on
Cleaned Dataset (data/processed/train_cleaned.csv)
---

## 📊 Model Performance

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Ridge Regression | $14,009 | $19,909 | 0.928 |
| XGBoost (engineered) | $14,855 | $21,234 | 0.910 |
| Gradient Boosting | $16,047 | $24,254 | 0.893 |
| Random Forest | $17,565 | $26,497 | 0.873 |
| Decision Tree | $27,784 | $41,680 | 0.685 |

---

## 🔧 Technical Stack

- **Data Processing:** Pandas, NumPy
- **Machine Learning:** scikit-learn, XGBoost
- **API Backend:** FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript
- **Version Control:** Git

---

## 📁 Project Structure
house-price-prediction/
├── data/
│   ├── raw/              # Original Kaggle dataset
│   └── processed/        # Cleaned training data
├── models/               # Saved ML models
├── notebooks/            # Jupyter exploration notebooks
├── src/
│   └── app.py            # FastAPI backend
├── frontend.html         # Web interface
├── requirements.txt      # Dependencies
└── README.md
---

## 🚀 How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Start the API:**
```bash
python src/app.py
```

**3. Open the frontend:**
**4. Make a prediction:**
- Enter house features in the form
- Click "Predict House Price"
- Get an instant AI-powered estimate

---

## 🧠 Key ML Concepts Applied

- **Exploratory Data Analysis** — correlation heatmaps, distribution analysis
- **Data Cleaning** — 4 missing value strategies, outlier removal
- **Feature Engineering** — 12 new features created (HouseAge, TotalSF, QualityXArea...)
- **Model Selection** — compared 5 algorithms with cross-validation
- **Log Transformation** — applied to skewed SalePrice distribution
- **Hyperparameter Tuning** — RandomizedSearchCV with 5-fold cross-validation

---

## 📈 Key Findings

1. **Overall Quality** is the strongest predictor (correlation: 0.796)
2. **Living Area** is second strongest (correlation: 0.735)
3. **Neighborhood** has significant impact — NoRidge median is 3× MeadowV
4. **Log transformation** improved validation R² from 0.09 → 0.93
5. **Feature engineering** reduced MAE by $1,179 on XGBoost

---

## 👨‍💻 Author

**Charbel Harb**  
AI Engineering Student  
Built as a complete learning project covering ML, Data Science, 
Software Engineering, and API Development.


