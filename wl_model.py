"""
NBA Win/Loss Probability Model
Train on one season's game logs, predict on the next.

Usage:
    python nba_wl_model.py --train 2023 --predict 2024
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    log_loss,
    accuracy_score,
    classification_report,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FEATURES = [
    "MIN",
    "FGM", "FGA", "FG_PCT",
    "FG3M", "FG3A", "FG3_PCT",
    "FTM", "FTA", "FT_PCT",
    "OREB", "DREB", "REB",
    "AST", "STL", "BLK",
    "TOV", "PF", "PTS",
]

TARGET = "WL"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_season(year: int) -> pd.DataFrame:
    path = f"nba_glogs_{year}.csv"
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean, encode target, drop rows with missing features."""
    df = df.copy()

    # Encode W/L -> 1/0; drop any rows that aren't cleanly W or L
    df[TARGET] = df[TARGET].map({"W": 1, "L": 0})
    df = df.dropna(subset=[TARGET] + FEATURES)
    df = df[df[TARGET].isin([0, 1])]

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)

    return X, y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_pipeline():
    scaler = StandardScaler()
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,              # inverse regularization strength; tune if needed
        solver="lbfgs",
        random_state=42,
    )
    return scaler, model


def train(X_train: pd.DataFrame, y_train: pd.Series):
    scaler, model = build_pipeline()
    X_scaled = scaler.fit_transform(X_train)
    model.fit(X_scaled, y_train)
    return scaler, model


def evaluate(model, scaler, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    X_scaled = scaler.transform(X_test)
    probs = model.predict_proba(X_scaled)[:, 1]   # P(Win)
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "roc_auc":  roc_auc_score(y_test, probs),
        "brier":    brier_score_loss(y_test, probs),
        "log_loss": log_loss(y_test, probs),
        "accuracy": accuracy_score(y_test, preds),
        "n_train":  None,   # filled in caller
        "n_test":   len(y_test),
    }
    return metrics, probs


# ---------------------------------------------------------------------------
# Coefficient inspection
# ---------------------------------------------------------------------------

def print_coefficients(model, feature_names):
    coefs = pd.Series(model.coef_[0], index=feature_names).sort_values(
        key=abs, ascending=False
    )
    print("\n--- Feature Coefficients (sorted by |magnitude|) ---")
    for feat, val in coefs.items():
        bar = "█" * int(abs(val) * 10)
        sign = "+" if val > 0 else "-"
        print(f"  {feat:<12} {sign}{abs(val):.4f}  {bar}")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_results(metrics: dict, train_year: int, predict_year: int):
    naive_brier = 0.25   # always predict 0.5
    naive_logloss = 0.693

    print(f"\n{'='*50}")
    print(f"  Train: {train_year} season  |  Predict: {predict_year} season")
    print(f"{'='*50}")
    print(f"  Rows trained on : {metrics['n_train']:,}")
    print(f"  Rows predicted  : {metrics['n_test']:,}")
    print(f"{'─'*50}")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}   (0.5 = random)")
    print(f"  Brier     : {metrics['brier']:.4f}   (naive baseline ≈ {naive_brier})")
    print(f"  Log-loss  : {metrics['log_loss']:.4f}   (naive baseline ≈ {naive_logloss:.3f})")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}   (threshold = 0.5)")
    print(f"{'='*50}\n")


def save_predictions(df_test: pd.DataFrame, probs: np.ndarray, predict_year: int):
    out = df_test[["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]].copy()
    out["P_WIN"] = probs.round(4)
    out["PRED_WL"] = np.where(probs >= 0.5, "W", "L")
    path = f"nba_wl_predictions_{predict_year}.csv"
    out.to_csv(path, index=False)
    print(f"Predictions saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="NBA W/L probability model")
    parser.add_argument("--train",   type=int, required=True, help="Training season year")
    parser.add_argument("--predict", type=int, required=True, help="Prediction season year")
    parser.add_argument("--save",    action="store_true",     help="Save predictions to CSV")
    args = parser.parse_args()

    print(f"Loading {args.train} season (train)...")
    df_train = load_season(args.train)
    X_train, y_train = preprocess(df_train)

    print(f"Loading {args.predict} season (test)...")
    df_test = load_season(args.predict)
    X_test, y_test = preprocess(df_test)

    print("Training model...")
    scaler, model = train(X_train, y_train)

    print("Evaluating...")
    metrics, probs = evaluate(model, scaler, X_test, y_test)
    metrics["n_train"] = len(y_train)

    print_results(metrics, args.train, args.predict)
    print_coefficients(model, FEATURES)

    if args.save:
        save_predictions(df_test, probs, args.predict)


if __name__ == "__main__":
    main()