# 🏗️ Concrete Compressive Strength Predictor
### MLR Model Deployment · Nature Scientific Reports Style

---

## 📁 Required Folder Structure

```
your_project/
├── app.py                    ← Main Streamlit application
├── requirements.txt          ← Python dependencies
├── concrete_mlr_model.pkl    ← Your trained MLR model
├── minmax_scaler.pkl         ← Your MinMaxScaler object
└── feature_names.pkl         ← List of 8 feature name strings
```

> ⚠️ All four files must be in the **same folder**. The app will not load your `.pkl` files if they are in a subfolder.

---

## ⚙️ Setup & Run Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your .pkl files
Copy `concrete_mlr_model.pkl`, `minmax_scaler.pkl`, and `feature_names.pkl` into the **same directory** as `app.py`.

### 3. Launch the app
```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

---

## 🔑 What the .pkl files must contain

| File | Expected content |
|------|-----------------|
| `concrete_mlr_model.pkl` | A fitted `sklearn.linear_model.LinearRegression` object |
| `minmax_scaler.pkl` | A fitted `sklearn.preprocessing.MinMaxScaler` object (fit on 8 features) |
| `feature_names.pkl` | A Python list of 8 strings in this order: `["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age (days)"]` |

---

## ✅ Fallback Mode
If the `.pkl` files are **not found**, the app automatically falls back to the paper's published coefficients so you can still demo all visualisations and the UI to your instructor.

---

## 🖥️ App Features at a Glance

| Feature | Description |
|---------|-------------|
| **Interactive Sidebar** | Sliders for all 8 concrete mix ingredients |
| **Real-time Prediction** | MPa result + Strength Category badge + Gauge chart |
| **Performance Dashboard** | R², RMSE, MAE, MAPE, MBE, WI, SI from 10-fold CV |
| **Actual vs Predicted Plot** | Scatter with 1:1 line & residual colour scale |
| **Residual Violin Plot** | Distribution of errors across test set |
| **Sensitivity Analysis** | Coefficient bar chart — shows Cement & Age dominate |
| **Normalization Explainer** | Step-by-step Max-Min process + live value table |
| **Model Equation** | Full β coefficient table from the paper |

---

## 📚 Reference
> Yeh, I.C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808.
