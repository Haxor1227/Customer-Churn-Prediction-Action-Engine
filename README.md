# 📊 Customer Churn Prediction & Action Engine

An end-to-end Machine Learning project that predicts customer churn and provides actionable retention strategies using a real-world telecom dataset.

---

## 🚀 Project Overview

Customer churn is a critical problem for businesses. This project builds a complete ML pipeline to:

* Predict whether a customer will churn
* Estimate churn probability
* Provide actionable recommendations to retain customers
* Visualize results through an interactive dashboard

---

## 🧠 Key Features

* 🔍 **Churn Prediction Model** (Random Forest)
* 📊 **Multi-feature Input System**
* ⚙️ **Feature Engineering & Preprocessing**
* 🤖 **Action Recommendation Engine**
* 🖥️ **Interactive Dashboard (Streamlit)**
* 📦 **Modular Code Structure**

---

## 📂 Project Structure

```
Customer-Churn-Prediction-Action-Engine/
│
├── app/
│   └── app.py                # Streamlit dashboard
│
├── data/
│   └── churn.csv            # Dataset
│
├── models/
│   ├── model.pkl            # Trained model
│   ├── scaler.pkl           # Feature scaler
│   └── features.pkl         # Feature list
│
├── src/
│   ├── preprocess.py        # Data preprocessing
│   ├── train.py             # Model training
│   ├── predict.py           # Prediction logic
│   ├── actions.py           # Recommendation system
│
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies Used

* **Python**
* **Pandas, NumPy**
* **Scikit-learn (Random Forest)**
* **Streamlit**
* **Pickle (Model Serialization)**

---

## 📊 Dataset

* Telco Customer Churn Dataset
* Features include:

  * Customer demographics
  * Service usage
  * Billing information
  * Contract details

---

## ⚙️ How It Works

1. **Data Preprocessing**

   * Handles missing values
   * Encodes categorical variables
   * Selects relevant features

2. **Model Training**

   * Uses Random Forest classifier
   * Scales features using StandardScaler

3. **Prediction Pipeline**

   * Loads trained model
   * Ensures feature consistency
   * Outputs churn probability

4. **Action Engine**

   * Suggests retention strategies based on customer profile

---

## 🖥️ Running the Project

### 1️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Train the model

```
python src/train.py
```

### 3️⃣ Run the dashboard

```
streamlit run app/app.py
```

---

## 📈 Sample Output

* Churn Probability Score
* Risk Level (Low / Medium / High)
* Recommended Action:

  * Offer discount
  * Provide onboarding support
  * Encourage long-term contract

---

## 🧠 Key ML Concepts Used

* Supervised Learning (Classification)
* Feature Engineering
* Model Evaluation
* Data Preprocessing
* Pipeline Consistency

---

## 💡 Challenges Faced

* Feature mismatch between training and inference
* Handling categorical encoding consistency
* Designing a clean ML pipeline

---

## 🚀 Future Improvements

* Add SHAP Explainability
* Deploy model online (AWS / Render)
* Add batch prediction (CSV upload)
* Improve UI with advanced visualizations

---

## 💼 Resume Description

> Developed an end-to-end customer churn prediction system using Random Forest, achieving reliable predictions and generating actionable retention strategies via a rule-based engine with an interactive Streamlit dashboard.

---

## 👨‍💻 Author

**Omdeep Mahida**

---

## ⭐ Acknowledgements

* Kaggle Telco Customer Churn Dataset
* Scikit-learn Documentation
* Streamlit Documentation

---
