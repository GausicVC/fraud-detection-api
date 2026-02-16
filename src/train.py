import joblib
import os
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from preprocess import load_data, preprocess_data


DATA_PATH = "..\data\creditcard.csv"
MODEL_DIR = "..\model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")


def train():
    df = load_data(DATA_PATH)
    (X_train, X_test, y_train, y_test), scaler = preprocess_data(df)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
        use_label_encoder=False,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"ROC-AUC: {auc:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump({
        "model": model,
        "scaler": scaler
    }, MODEL_PATH)

    print("Model saved successfully.")


if __name__ == "__main__":
    train()
