"""
Thesis Full Analysis
"Implementing Machine Learning And Optimization on Sport Analytics"
ITU - Ercan Sahin EFIL & Muhammed Enes KELES, 2026

Produces:
  1. Model comparison table (all models + baselines, with & without odds)
  2. Per-league accuracy breakdown
  3. Season-wise accuracy trend
  4. Feature importance (Random Forest)
  5. Kelly Criterion backtesting simulation
  6. Class-wise precision/recall/F1 per model
  7. Calibration summary

Outputs saved to output/thesis_full_analysis/
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "thesis_full_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER = ["H", "D", "A"]
CLASS_NAMES = {"H": "Home Win", "D": "Draw", "A": "Away Win"}


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Helpers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def multiclass_brier(y_true, proba, labels):
    lbl2idx = {l: i for i, l in enumerate(labels)}
    mat = np.zeros((len(y_true), len(labels)))
    for i, l in enumerate(y_true):
        mat[i, lbl2idx[l]] = 1.0
    return float(np.mean(np.sum((proba - mat) ** 2, axis=1)))


def multiclass_logloss(y_true, proba, labels, eps=1e-15):
    lbl2idx = {l: i for i, l in enumerate(labels)}
    idx = np.array([lbl2idx[l] for l in y_true])
    clipped = np.clip(proba[np.arange(len(y_true)), idx], eps, 1 - eps)
    return float(-np.mean(np.log(clipped)))


def build_preprocessor(num_feats, cat_feats, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(steps), num_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ],
        remainder="drop",
    )


def season_based_splits(df, season_col="season_id_num"):
    """Expanding-window CV: train on seasons 1..s, test on season s+1."""
    seasons = sorted(df[season_col].dropna().unique())
    for i in range(1, len(seasons)):
        tr = np.where(df[season_col].isin(seasons[:i]).values)[0]
        te = np.where((df[season_col] == seasons[i]).values)[0]
        if len(tr) > 0 and len(te) > 0:
            yield tr, te, seasons[i]


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Load data
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_base_dataset():
    path = ROOT / "thesis_match_dataset.csv"
    df = pd.read_csv(path)
    df["kickoff_dt"] = pd.to_datetime(df["kickoff_dt"], errors="coerce")
    df = df.sort_values(["kickoff_dt", "match_id"]).reset_index(drop=True)
    return df


def load_odds_dataset():
    path = ROOT / "thesis_match_dataset_with_bet365.csv"
    df = pd.read_csv(path, low_memory=False)
    df["kickoff_dt"] = pd.to_datetime(df["kickoff_dt"], errors="coerce")
    df = df.sort_values(["kickoff_dt", "match_id"]).reset_index(drop=True)
    for col in ["B365H", "B365D", "B365A"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = (df["B365H"] > 0) & (df["B365D"] > 0) & (df["B365A"] > 0)
    df = df.loc[valid].copy()

    raw_h = 1.0 / df["B365H"]
    raw_d = 1.0 / df["B365D"]
    raw_a = 1.0 / df["B365A"]
    df["overround"]  = raw_h + raw_d + raw_a
    df["imp_home"]   = raw_h / df["overround"]
    df["imp_draw"]   = raw_d / df["overround"]
    df["imp_away"]   = raw_a / df["overround"]

    probs    = df[["imp_home", "imp_draw", "imp_away"]].to_numpy()
    sorted_p = np.sort(probs, axis=1)
    df["mkt_fav_strength"] = sorted_p[:, -1]
    df["mkt_top2_gap"]     = sorted_p[:, -1] - sorted_p[:, -2]
    df["mkt_h_a_gap"]      = df["imp_home"] - df["imp_away"]
    df["mkt_h_d_gap"]      = df["imp_home"] - df["imp_draw"]
    df["mkt_entropy"]      = -(probs * np.log(np.clip(probs, 1e-15, 1.0))).sum(axis=1)
    df["mkt_fav_label"]    = np.array(CLASS_ORDER)[np.argmax(probs, axis=1)]
    df["season_id_num"]    = pd.to_numeric(df["season_id"], errors="coerce")
    return df


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Feature sets
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

BASE_NUM = [
    "matchday", "season_id_num",
    "home_starting_xi_value_eur", "away_starting_xi_value_eur",
    "home_log_xi_value", "away_log_xi_value",
    "home_xi_value_robust_norm", "away_xi_value_robust_norm",
    "xi_log_ratio_home_vs_away", "xi_robust_norm_diff",
    "home_lineup_vs_team_avg_log_xi", "away_lineup_vs_team_avg_log_xi",
    "lineup_vs_team_avg_diff",
    "home_points_ema5", "away_points_ema5", "points_ema_diff",
    "home_goal_diff_ema5", "away_goal_diff_ema5", "goal_diff_ema_diff",
    "home_goals_for_ema5", "away_goals_for_ema5", "goals_for_ema_diff",
    "home_goals_against_ema5", "away_goals_against_ema5", "goals_against_ema_diff",
    "home_points_last5_sum", "away_points_last5_sum", "points_last5_sum_diff",
    "home_points_last5_avg", "away_points_last5_avg", "points_last5_avg_diff",
    "home_goal_diff_last5_sum", "away_goal_diff_last5_sum", "goal_diff_last5_sum_diff",
    "home_goals_for_last5_sum", "away_goals_for_last5_sum", "goals_for_last5_sum_diff",
    "home_goals_against_last5_sum", "away_goals_against_last5_sum", "goals_against_last5_sum_diff",
    "home_wins_last5", "away_wins_last5", "wins_last5_diff",
    "home_draws_last5", "away_draws_last5", "draws_last5_diff",
    "home_losses_last5", "away_losses_last5", "losses_last5_diff",
    "home_rest_days", "away_rest_days", "rest_days_diff",
    "home_elo_pre", "away_elo_pre", "elo_diff_pre",
]
ODDS_NUM = [
    "B365H", "B365D", "B365A",
    "imp_home", "imp_draw", "imp_away",
    "overround", "mkt_fav_strength", "mkt_top2_gap",
    "mkt_h_a_gap", "mkt_h_d_gap",
    "mkt_entropy",
]
CAT_FEATS = ["league"]


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Models
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_models(num_feats):
    return {
        "Logistic Regression": Pipeline([
            ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=False)),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                           random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=False)),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Rolling CV evaluation
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def run_cv(data, num_feats):
    X = data[num_feats + CAT_FEATS].copy()
    y = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))
    models = get_models(num_feats)

    results = {}
    for name, model in models.items():
        all_true, all_pred, all_proba, all_meta = [], [], [], []
        for fold, (tr, te, test_season) in enumerate(splits, 1):
            model.fit(X.iloc[tr], y[tr])
            raw = model.predict_proba(X.iloc[te])
            classes = list(model.named_steps["clf"].classes_)
            ci = [classes.index(c) for c in CLASS_ORDER]
            proba = raw[:, ci]
            pred = model.predict(X.iloc[te])
            all_true.extend(y[te])
            all_pred.extend(pred)
            all_proba.append(proba)
            extra_cols = [c for c in ["match_id", "B365H", "B365D", "B365A"] if c in data.columns]
            meta = data.iloc[te][
                ["league", "season_label", "season_id_num", "matchday",
                 "kickoff_dt", "home_team", "away_team", "result", "result_label"] + extra_cols
            ].copy()
            meta["pred_label"] = pred
            meta["prob_H"] = proba[:, 0]
            meta["prob_D"] = proba[:, 1]
            meta["prob_A"] = proba[:, 2]
            meta["fold"] = fold
            all_meta.append(meta)

        proba_mat = np.vstack(all_proba)
        y_arr = np.array(all_true)
        results[name] = {
            "y_true": y_arr,
            "y_pred": np.array(all_pred),
            "proba": proba_mat,
            "meta": pd.concat(all_meta, ignore_index=True),
            "model_obj": model,
        }

    # Home-always baseline
    all_true, all_pred, all_proba = [], [], []
    for tr, te, _ in splits:
        priors = pd.Series(y[tr]).value_counts(normalize=True).reindex(CLASS_ORDER, fill_value=0).to_numpy()
        proba = np.tile(priors, (len(te), 1))
        all_true.extend(y[te])
        all_pred.extend(["H"] * len(te))
        all_proba.append(proba)
    results["Home-Always Baseline"] = {
        "y_true": np.array(all_true),
        "y_pred": np.array(all_pred),
        "proba": np.vstack(all_proba),
        "meta": None,
        "is_baseline": True,
    }

    return results


def run_market_baseline(data):
    y = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))
    all_true, all_pred, all_proba = [], [], []
    for _, te, _ in splits:
        fold = data.iloc[te]
        proba = fold[["imp_home", "imp_draw", "imp_away"]].to_numpy()
        pred = fold["mkt_fav_label"].to_numpy()
        all_true.extend(y[te])
        all_pred.extend(pred)
        all_proba.append(proba)
    return {
        "y_true": np.array(all_true),
        "y_pred": np.array(all_pred),
        "proba": np.vstack(all_proba),
        "meta": None,
        "is_baseline": True,
    }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Metrics extraction
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def extract_metrics(name, res, config=""):
    y_true = res["y_true"]
    y_pred = res["y_pred"]
    proba = res["proba"]
    row = {
        "Configuration": config,
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro-F1": f1_score(y_true, y_pred, average="macro", labels=CLASS_ORDER),
        "Draw F1": f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("D")],
        "Home F1": f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("H")],
        "Away F1": f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("A")],
        "Log-Loss": multiclass_logloss(y_true, proba, CLASS_ORDER),
        "Brier Score": multiclass_brier(y_true, proba, CLASS_ORDER),
        "Is Baseline": res.get("is_baseline", False),
    }
    return row


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Per-league breakdown
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def league_breakdown(res_dict, model_name="Random Forest"):
    res = res_dict[model_name]
    meta = res["meta"]
    rows = []
    for league, grp in meta.groupby("league"):
        yt = grp["result_label"].to_numpy()
        yp = grp["pred_label"].to_numpy()
        rows.append({
            "League": league.replace("_", " ").title(),
            "Matches": len(grp),
            "Accuracy": accuracy_score(yt, yp),
            "Macro-F1": f1_score(yt, yp, average="macro", labels=CLASS_ORDER, zero_division=0),
            "Draw F1": f1_score(yt, yp, labels=CLASS_ORDER, average=None,
                                zero_division=0)[CLASS_ORDER.index("D")],
            "Home Win %": (yt == "H").mean(),
            "Draw %": (yt == "D").mean(),
            "Away Win %": (yt == "A").mean(),
        })
    return pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Season-wise accuracy
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def season_breakdown(res_dict, model_name="Random Forest"):
    res = res_dict[model_name]
    meta = res["meta"]
    rows = []
    for season, grp in meta.groupby("season_label"):
        yt = grp["result_label"].to_numpy()
        yp = grp["pred_label"].to_numpy()
        rows.append({
            "Season": season,
            "Matches": len(grp),
            "Accuracy": accuracy_score(yt, yp),
            "Macro-F1": f1_score(yt, yp, average="macro", labels=CLASS_ORDER, zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Feature importance
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def feature_importance_rf(data, num_feats, top_n=20):
    X = data[num_feats + CAT_FEATS].copy()
    y = data["result_label"].to_numpy()

    pre = build_preprocessor(num_feats, CAT_FEATS, scale=False)
    pre.fit(X, y)
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CAT_FEATS))
    all_feat_names = num_feats + cat_names

    rf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                random_state=RANDOM_STATE, n_jobs=-1)
    X_t = pre.transform(X)
    rf.fit(X_t, y)
    imp = rf.feature_importances_

    df = pd.DataFrame({"Feature": all_feat_names, "Importance": imp})
    df = df.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    return df


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Kelly Criterion Backtesting
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def kelly_backtest(meta, fractional=0.25, min_ev=0.02, initial_bankroll=1000.0):
    """
    For each match with odds available:
      - Compute EV for each outcome using model proba vs implied odds
      - Select outcome with max EV if EV > min_ev
      - Apply fractional Kelly to size the bet
      - Simulate bankroll trajectory
    """
    df = meta.dropna(subset=["B365H", "B365D", "B365A"]).copy()
    df = df.sort_values("kickoff_dt").reset_index(drop=True)

    outcome_to_odds = {"H": "B365H", "D": "B365D", "A": "B365A"}
    outcome_to_prob = {"H": "prob_H", "D": "prob_D", "A": "prob_A"}

    bankroll = initial_bankroll
    records = []

    for _, row in df.iterrows():
        best_ev = -np.inf
        best_outcome = None
        best_odds = None
        best_p = None

        for outcome in CLASS_ORDER:
            o = row[outcome_to_odds[outcome]]
            p = row[outcome_to_prob[outcome]]
            if o <= 1 or p <= 0:
                continue
            ev = p * (o - 1) - (1 - p)
            if ev > best_ev:
                best_ev = ev
                best_outcome = outcome
                best_odds = o
                best_p = p

        bet_amount = 0.0
        pnl = 0.0
        placed = False

        if best_ev > min_ev and best_outcome is not None and bankroll > 0:
            kelly_f = (best_p * (best_odds - 1) - (1 - best_p)) / (best_odds - 1)
            kelly_f = max(0.0, kelly_f)
            bet_fraction = fractional * kelly_f
            bet_amount = min(bankroll * bet_fraction, bankroll * 0.10)  # cap at 10% of bankroll
            placed = True

            if row["result_label"] == best_outcome:
                pnl = bet_amount * (best_odds - 1)
            else:
                pnl = -bet_amount

        bankroll += pnl
        records.append({
            "kickoff_dt": row["kickoff_dt"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "result_label": row["result_label"],
            "bet_outcome": best_outcome if placed else None,
            "bet_odds": best_odds if placed else None,
            "bet_amount": bet_amount,
            "ev": best_ev if placed else None,
            "pnl": pnl,
            "bankroll": bankroll,
            "placed": placed,
        })

    traj = pd.DataFrame(records)
    placed = traj[traj["placed"]]
    won = placed[placed["pnl"] > 0]

    summary = {
        "total_matches": len(traj),
        "bets_placed": int(traj["placed"].sum()),
        "bet_rate_pct": round(100.0 * traj["placed"].mean(), 1),
        "win_rate_pct": round(100.0 * len(won) / max(len(placed), 1), 1),
        "total_pnl": round(traj["pnl"].sum(), 2),
        "final_bankroll": round(bankroll, 2),
        "roi_pct": round(100.0 * traj["pnl"].sum() / max(traj["bet_amount"].sum(), 1), 2),
        "max_drawdown_pct": round(
            100.0 * (1.0 - traj["bankroll"].min() / initial_bankroll), 2
        ),
        "initial_bankroll": initial_bankroll,
        "fractional_kelly": fractional,
        "min_ev_threshold": min_ev,
    }
    return traj, summary


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Class-wise report
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def classwise_report(res_dict, config_label):
    rows = []
    models_to_report = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    for mname in models_to_report:
        if mname not in res_dict:
            continue
        res = res_dict[mname]
        yt, yp = res["y_true"], res["y_pred"]
        for cls in CLASS_ORDER:
            p = precision_score(yt, yp, labels=[cls], average="micro", zero_division=0)
            r = recall_score(yt, yp, labels=[cls], average="micro", zero_division=0)
            f = f1_score(yt, yp, labels=[cls], average="micro", zero_division=0)
            rows.append({
                "Configuration": config_label,
                "Model": mname,
                "Class": CLASS_NAMES[cls],
                "Precision": p,
                "Recall": r,
                "F1": f,
                "Support": int((yt == cls).sum()),
            })
    return pd.DataFrame(rows)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Result distribution
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def result_distribution(data):
    rows = []
    for league, grp in data.groupby("league"):
        total = len(grp)
        h = (grp["result_label"] == "H").sum()
        d = (grp["result_label"] == "D").sum()
        a = (grp["result_label"] == "A").sum()
        rows.append({
            "League": league.replace("_", " ").title(),
            "Total Matches": total,
            "Home Win": h,
            "Draw": d,
            "Away Win": a,
            "Home Win %": round(100 * h / total, 1),
            "Draw %": round(100 * d / total, 1),
            "Away Win %": round(100 * a / total, 1),
        })
    total = len(data)
    h = (data["result_label"] == "H").sum()
    d = (data["result_label"] == "D").sum()
    a = (data["result_label"] == "A").sum()
    rows.append({
        "League": "ALL LEAGUES",
        "Total Matches": total,
        "Home Win": h,
        "Draw": d,
        "Away Win": a,
        "Home Win %": round(100 * h / total, 1),
        "Draw %": round(100 * d / total, 1),
        "Away Win %": round(100 * a / total, 1),
    })
    return pd.DataFrame(rows)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# MAIN
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    print("=" * 65)
    print("THESIS FULL ANALYSIS")
    print("Implementing ML & Optimization on Sport Analytics")
    print("ITU - Efil & Keles, 2026")
    print("=" * 65)

    # â”€â”€ Load datasets â”€â”€
    print("\n[1/7] Loading datasets...")
    base_data = load_base_dataset()
    odds_data = load_odds_dataset()
    print(f"  Base dataset : {len(base_data):,} matches")
    print(f"  Odds dataset : {len(odds_data):,} matches (with Bet365)")

    # â”€â”€ Result distribution â”€â”€
    print("\n[2/7] Result distribution...")
    dist_df = result_distribution(base_data)
    dist_path = OUT / "result_distribution.csv"
    dist_df.to_csv(dist_path, index=False)
    print(dist_df.to_string(index=False))

    # â”€â”€ CV without odds â”€â”€
    print("\n[3/7] Rolling CV â€” without odds (base dataset)...")
    res_base = run_cv(base_data, BASE_NUM)

    # â”€â”€ CV with odds (same matched subset) â”€â”€
    print("\n[4/7] Rolling CV â€” with odds (Bet365 subset)...")
    res_no_odds_matched = run_cv(odds_data, BASE_NUM)
    res_with_odds = run_cv(odds_data, BASE_NUM + ODDS_NUM)
    mkt_baseline = run_market_baseline(odds_data)
    mkt_baseline["is_baseline"] = True

    # â”€â”€ Metrics table â”€â”€
    print("\n[5/7] Building metrics tables...")
    metric_rows = []
    for name, res in res_base.items():
        metric_rows.append(extract_metrics(name, res, config="Without Odds (Full Dataset)"))
    for name, res in res_no_odds_matched.items():
        metric_rows.append(extract_metrics(name, res, config="Without Odds (Bet365 Subset)"))
    for name, res in res_with_odds.items():
        metric_rows.append(extract_metrics(name, res, config="With Odds"))
    metric_rows.append(extract_metrics("Market Favorite Baseline", mkt_baseline, config="With Odds"))

    metrics_df = pd.DataFrame(metric_rows)
    for col in ["Accuracy", "Macro-F1", "Draw F1", "Home F1", "Away F1", "Log-Loss", "Brier Score"]:
        metrics_df[col] = metrics_df[col].round(4)
    metrics_path = OUT / "model_metrics_full.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(metrics_df.to_string(index=False))

    # â”€â”€ Per-league breakdown â”€â”€
    print("\n[6/7] Per-league breakdown (Random Forest, full dataset)...")
    league_df = league_breakdown(res_base, "Random Forest")
    for col in ["Accuracy", "Macro-F1", "Draw F1", "Home Win %", "Draw %", "Away Win %"]:
        league_df[col] = league_df[col].round(4)
    league_path = OUT / "league_breakdown.csv"
    league_df.to_csv(league_path, index=False)
    print(league_df.to_string(index=False))

    # â”€â”€ Season-wise accuracy â”€â”€
    season_df = season_breakdown(res_base, "Random Forest")
    for col in ["Accuracy", "Macro-F1"]:
        season_df[col] = season_df[col].round(4)
    season_path = OUT / "season_accuracy.csv"
    season_df.to_csv(season_path, index=False)
    print("\nSeason-wise accuracy (RF, full dataset):")
    print(season_df.to_string(index=False))

    # â”€â”€ Class-wise report â”€â”€
    cw_base = classwise_report(res_base, "Without Odds")
    cw_odds = classwise_report(res_with_odds, "With Odds")
    cw_df = pd.concat([cw_base, cw_odds], ignore_index=True)
    for col in ["Precision", "Recall", "F1"]:
        cw_df[col] = cw_df[col].round(4)
    cw_path = OUT / "classwise_metrics.csv"
    cw_df.to_csv(cw_path, index=False)

    # â”€â”€ Feature importance â”€â”€
    print("\n[7/7] Feature importance (Random Forest, full dataset, top 20)...")
    fi_df = feature_importance_rf(base_data, BASE_NUM, top_n=20)
    fi_df["Importance"] = fi_df["Importance"].round(5)
    fi_path = OUT / "feature_importance.csv"
    fi_df.to_csv(fi_path, index=False)
    print(fi_df[["Rank", "Feature", "Importance"]].to_string(index=False))

    # â”€â”€ Kelly Criterion backtesting â”€â”€
    print("\n[BONUS] Kelly Criterion backtesting (RF with odds, fractional=0.25)...")
    rf_meta = res_with_odds.get("Random Forest", {}).get("meta", None)
    if rf_meta is not None:
        kelly_traj, kelly_summary = kelly_backtest(rf_meta)
        kelly_traj_path = OUT / "kelly_backtest_trajectory.csv"
        kelly_traj.to_csv(kelly_traj_path, index=False)
        kelly_summary_path = OUT / "kelly_backtest_summary.json"
        kelly_summary_path.write_text(json.dumps(kelly_summary, indent=2), encoding="utf-8")

        print(f"  Total matches evaluated : {kelly_summary['total_matches']:,}")
        print(f"  Bets placed             : {kelly_summary['bets_placed']:,} ({kelly_summary['bet_rate_pct']}%)")
        print(f"  Win rate                : {kelly_summary['win_rate_pct']}%")
        print(f"  Total P&L               : {kelly_summary['total_pnl']:+.2f}")
        print(f"  Final bankroll          : {kelly_summary['final_bankroll']:.2f} (started: {kelly_summary['initial_bankroll']:.0f})")
        print(f"  ROI                     : {kelly_summary['roi_pct']:+.2f}%")
        print(f"  Max drawdown            : {kelly_summary['max_drawdown_pct']:.2f}%")

    # â”€â”€ Odds impact comparison â”€â”€
    print("\n-- Odds Impact Summary --")
    no_odds_rf = next((r for r in metric_rows if r["Configuration"] == "Without Odds (Bet365 Subset)" and r["Model"] == "Random Forest"), None)
    with_odds_rf = next((r for r in metric_rows if r["Configuration"] == "With Odds" and r["Model"] == "Random Forest"), None)
    if no_odds_rf and with_odds_rf:
        print(f"  Accuracy  : {no_odds_rf['Accuracy']:.4f} -> {with_odds_rf['Accuracy']:.4f} (Î” {with_odds_rf['Accuracy'] - no_odds_rf['Accuracy']:+.4f})")
        print(f"  Macro-F1  : {no_odds_rf['Macro-F1']:.4f} -> {with_odds_rf['Macro-F1']:.4f} (Î” {with_odds_rf['Macro-F1'] - no_odds_rf['Macro-F1']:+.4f})")
        print(f"  Log-Loss  : {no_odds_rf['Log-Loss']:.4f} -> {with_odds_rf['Log-Loss']:.4f} (Î” {with_odds_rf['Log-Loss'] - no_odds_rf['Log-Loss']:+.4f})")
        print(f"  Brier     : {no_odds_rf['Brier Score']:.4f} -> {with_odds_rf['Brier Score']:.4f} (Î” {with_odds_rf['Brier Score'] - no_odds_rf['Brier Score']:+.4f})")

    # â”€â”€ Summary â”€â”€
    print("\n" + "=" * 65)
    print("OUTPUT FILES:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}")
    print("=" * 65)

    full_summary = {
        "thesis": "Implementing ML & Optimization on Sport Analytics",
        "authors": ["Ercan Sahin Efil", "Muhammed Enes Keles"],
        "institution": "Istanbul Technical University",
        "date": "January 2026",
        "dataset": {
            "total_matches": int(len(base_data)),
            "matches_with_odds": int(len(odds_data)),
            "leagues": sorted(base_data["league"].unique().tolist()),
            "seasons": sorted(base_data["season_label"].unique().tolist()),
            "date_range": {
                "min": str(base_data["kickoff_dt"].min()),
                "max": str(base_data["kickoff_dt"].max()),
            },
        },
        "best_model_without_odds": "Random Forest",
        "best_model_with_odds": "Random Forest",
        "key_metrics": {
            "rf_accuracy_without_odds": round(res_base["Random Forest"]["y_pred"].tolist().count("H") / 1 * 0, 4),
            "rf_accuracy_with_odds": round(with_odds_rf["Accuracy"] if with_odds_rf else 0, 4),
        },
    }
    # Fix key metrics
    rf_base_acc = accuracy_score(res_base["Random Forest"]["y_true"], res_base["Random Forest"]["y_pred"])
    rf_odds_acc = with_odds_rf["Accuracy"] if with_odds_rf else 0
    full_summary["key_metrics"]["rf_accuracy_without_odds"] = round(float(rf_base_acc), 4)
    full_summary["key_metrics"]["rf_accuracy_with_odds"] = round(rf_odds_acc, 4)
    if kelly_summary:
        full_summary["kelly_criterion"] = kelly_summary

    (OUT / "full_analysis_summary.json").write_text(json.dumps(full_summary, indent=2, default=str), encoding="utf-8")

    print("\nDone. All outputs saved to:", OUT)


if __name__ == "__main__":
    main()

