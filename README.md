# housing-price-prediction-latam

# Real Estate Price Prediction in Latin America

This repository contains a collection of data science workflows and predictive machine learning models built to estimate apartment prices in Latin American hubs (Buenos Aires and Mexico City, Mexico). This project brings together exploratory data analysis, geographic plotting, categorical feature engineering, and robust linear workflows developed as part of the WorldQuant University (WQU) Applied Data Science Lab.

---

## 📂 Repository Structure (Buenos Aires)

* **`price-and-size.ipynb`**: Investigates the foundational linear relationship between a property's total surface area and its pricing structure.
* **`price-and-location.ipynb`**: Explores the influence of broader latitude and longitude data on housing market valuations.
* **`price-and-neighborhood.ipynb`**: Tackles categorical text data encoding to map specific high-influence localized districts.
* **`price-and-everything.ipynb`**: Combines multi-feature variables simultaneously to engineer a comprehensive linear model.

---

## 📈 Learning Roadmap & Core Core Concepts

### 🏠 Step (Project) 1: Predicting Price with Property Size
* Explored data distribution shapes and right-skewed parameters.
* Calculated foundational baseline benchmarks using target averages.
* Fitted single-variable linear models to map size metrics directly to market costs.

### 📍 Step (Project) 2: Predicting Price with Property Location
* Investigated how broader regional geography dictates property value.
* Learned methods to clean spatial datasets, process coordinate points, and incorporate dimensional location data into matrix formats.
* Visualized structural clustering using scatter map layouts to identify localized asset hotspots.

### 🏘️ Step (Project) 3: Predicting Price with Property Neighborhood
* Focused on leveraging granular, text-based neighborhood classifications to isolate neighborhood premiums.
* Handled high- and low-cardinality categorical data vectors cleanly without breaking pipeline layouts.
* Discovered target metrics and categorical encoding structures to smoothly transition text descriptions into mathematical weights.

### 🏗️ Step (Project) 4: Building a Comprehensive Price Prediction Model
* Combined property size, geographic coordinates, and neighborhood metrics concurrently into a multi-feature matrix.
* Addressed advanced linear considerations, including data leakage mitigation, low/high cardinality column reduction, and multicollinearity controls.
* Constructed comprehensive end-to-end processing pipelines using scikit-learn.

---

## 🛠️ Tech Stack & Processing Pipeline
* **Environment:** JupyterLab / Python 3.11+
* **Data Manipulation:** `pandas`, `numpy`, `glob`
* **Plotting & Visualization:** `matplotlib`, `seaborn`, `plotly` / `mapbox`
* **Machine Learning Pipeline:**
```python
from category_encoders import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

# Robust pipeline combining feature scaling, imputation, and regularization
model = make_pipeline(
    OneHotEncoder(use_cat_names=True),
    SimpleImputer(),
    Ridge()
)
