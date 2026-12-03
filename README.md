# Customer Churn Prediction Using Machine Learning

## Project Overview
This project predicts whether a customer is likely to leave a company (Churn) or continue using its services (Stay) using Machine Learning.

The application allows users to enter customer details and receive a churn prediction with probability percentages through a Streamlit web interface.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Dataset
IBM Telco Customer Churn dataset.

- Original records: 7,043
- Features: 21
- Target column: Churn

## Machine Learning Model
Random Forest Classifier

## Model Performance
- Accuracy: 76.83%
- Churn Precision: 55%
- Churn Recall: 67%
- Churn F1-Score: 61%

These results are based on the model evaluation performed during training.

## Project Features
- Customer data preprocessing
- Exploratory data analysis
- Categorical data encoding
- Machine Learning model training
- Customer churn prediction
- Churn risk probability
- Interactive Streamlit interface

## How to Run the Project

### 1. Install the required libraries
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```

### 3. Run the application
```bash
streamlit run app.py
```

## Project Files
- `app.py` – Streamlit web application
- `train.py` – Model training script
- `requirements.txt` – Required Python libraries
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` – Dataset
- `churn_model.pkl` – Trained Machine Learning model
- `model_columns.pkl` – Model feature columns

## Conclusion
This project demonstrates how Machine Learning can help businesses identify customers who may leave their services and understand customer retention risks.