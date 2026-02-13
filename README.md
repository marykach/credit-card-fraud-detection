# Credit Card Fraud Detection using Machine Learning

##  Author
Meryem Kachani

##  Project Description
This project aims to detect fraudulent credit card transactions using supervised machine learning algorithms. Due to the highly imbalanced nature of the dataset, SMOTE was applied to balance the classes. MLflow was used to track experiments and compare model performance.

##  Dataset
The dataset used in this project is publicly available on Kaggle:
Credit Card Fraud Detection Dataset  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Download the dataset and place the file `creditcard.csv` in the root directory of the project before running the script.

- Source: Kaggle - Credit Card Fraud Detection
- Total transactions: 284,807
- Fraud cases: 492
- Severe class imbalance (<0.2% fraud)

##  Models Implemented
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest (with SMOTE)

##  Evaluation Metrics
- Precision
- Recall
- F1-score
- ROC-AUC

##  Final Model
Random Forest with SMOTE achieved the best balance between precision and recall.

##  Tools & Libraries
- Python
- Scikit-learn
- Pandas
- Matplotlib
- SMOTE (imblearn)
- MLflow

##  How to Run the Project

```bash
pip install -r requirements.txt
python main.py
mlflow ui
