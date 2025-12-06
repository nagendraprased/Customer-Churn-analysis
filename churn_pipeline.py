#!/usr/bin/env python3

import argparse, os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

def load_data(path):
    print("Loading data:", path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df

def clean(df):
    print("Cleaning and preprocessing...")
    # fill numeric NaN
    num_cols = df.select_dtypes(include=['float64','int64']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # fill categorical NaN
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna("Missing")

    return df

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, pos_label="Yes", zero_division=0),
        "recall": recall_score(y_test, preds, pos_label="Yes", zero_division=0),
        "f1": f1_score(y_test, preds, pos_label="Yes", zero_division=0),
        "roc_auc": roc_auc_score((y_test=="Yes").astype(int), probs)
    }
    return metrics, preds, probs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", default="output_big")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_data(args.data)
    df = clean(df)

    if "Churn" not in df.columns:
        raise SystemExit("ERROR: 'Churn' column not found in the CSV. Check column name/case.")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    # ----------------------------
    # UPSAMPLING MINORITY CLASS (Yes)
    # ----------------------------
    train_df = X_train.copy()
    train_df['Churn'] = y_train.values

    pos = train_df[train_df['Churn'] == 'Yes']
    neg = train_df[train_df['Churn'] == 'No']

    if len(pos) > 0:
        pos_upsampled = pos.sample(n=len(neg), replace=True, random_state=42)
        train_bal = pd.concat([neg, pos_upsampled]).sample(frac=1, random_state=42).reset_index(drop=True)

        y_train = train_bal['Churn']
        X_train = train_bal.drop(columns=['Churn'])

        print(f"After upsampling: pos={sum(y_train=='Yes')}, neg={sum(y_train=='No')}, total={len(y_train)}")
    else:
        print("Warning: Training data contains NO 'Yes' samples.")

    # Preprocessor
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols)
    ])

    print("Training models...")
    log_model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight='balanced'))])
    rf_model  = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42))])

    log_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    print("Evaluating models...")
    m1, preds1, probs1 = evaluate(log_model, X_test, y_test)
    m2, preds2, probs2 = evaluate(rf_model, X_test, y_test)

    print("\nLogisticRegression - Confusion Matrix (true rows, pred columns):")
    print(confusion_matrix(y_test, preds1, labels=["Yes","No"]))
    print("\nLogisticRegression - Classification Report:")
    print(classification_report(y_test, preds1, labels=["Yes","No"], zero_division=0))

    print("\nRandomForest - Confusion Matrix (true rows, pred columns):")
    print(confusion_matrix(y_test, preds2, labels=["Yes","No"]))
    print("\nRandomForest - Classification Report:")
    print(classification_report(y_test, preds2, labels=["Yes","No"], zero_division=0))

    print("Saving models...")
    joblib.dump(log_model, os.path.join(args.outdir, "logistic.joblib"))
    joblib.dump(rf_model, os.path.join(args.outdir, "random_forest.joblib"))

    print("\nDone. Outputs saved to", args.outdir)
    print("\n        model       accuracy  precision  recall     f1     roc_auc")
    print("LogisticRegression   {:.4f}   {:.4f}   {:.4f}   {:.4f}   {:.4f}".format(
        m1["accuracy"], m1["precision"], m1["recall"], m1["f1"], m1["roc_auc"]
    ))
    print("RandomForest         {:.4f}   {:.4f}   {:.4f}   {:.4f}   {:.4f}".format(
        m2["accuracy"], m2["precision"], m2["recall"], m2["f1"], m2["roc_auc"]
    ))

if __name__ == "__main__":
    main()