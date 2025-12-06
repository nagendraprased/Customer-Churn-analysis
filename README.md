📌 Customer Churn Prediction Pipeline — Step-by-Step Guide

This project builds a complete machine learning pipeline to predict customer churn using Logistic Regression and Random Forest.

✅ 1. Create Virtual Environment
python3 -m venv venv

Activate it:

Linux/macOS:

source venv/bin/activate

✅ 2. Install Dependencies
pip install -r requirements.txt

✅ 3. Generate Dataset (if not available)

If you have a script:

python generate_churn.py --out churn_big.csv --rows 50000 --seed 42


Or create a quick churn dataset:

python churn_generator.py    # if you create your own

✅ 4. Run the Churn Pipeline
python churn_pipeline.py --data churn_big.csv --outdir output_big --test-size 0.2


This will:

✔ Load & clean data
✔ Upsample minority class
✔ Train Logistic Regression & Random Forest
✔ Evaluate both models
✔ Print confusion matrices & reports
✔ Save models to output_big/

✅ 5. Output Files Saved

Inside output_big/ you will find:

logistic.joblib
random_forest.joblib


These are your trained models.

✅ 6. Evaluate Model Results

The script prints:

accuracy

precision

recall

f1-score

roc_auc

confusion matrix

classification report

Example:

LogisticRegression - Confusion Matrix
RandomForest - Classification Report

✅ 7. Project Structure
churn_project/
│── churn_pipeline.py
│── generate_churn.py
│── churn_big.csv
│── requirements.txt
│── output_big/
│── venv/
└── README.md

✅ 8. How to Predict on New Data
import joblib, pandas as pd

model = joblib.load('output_big/random_forest.joblib')
df = pd.read_csv('new_customers.csv')
preds = model.predict(df)
print(preds)

✅ 9. Deactivate Environment (Optional)
deactivate

🚀 Done!

You now have a complete churn prediction pipeline with clear steps.