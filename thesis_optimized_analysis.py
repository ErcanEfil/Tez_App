"""
Thesis OPTIMIZED Analysis
"Implementing Machine Learning And Optimization on Sport Analytics"
ITU - Ercan Sahin EFIL & Muhammed Enes KELES, 2026

Bu script 4 konfigurasyonu karsilastirir:
  A) Base (onceki deney)
  B) Base + Odds
  C) Enhanced (venue-split + H2H + motivasyon)
  D) Enhanced + Odds  <-- yeni
  E) Enhanced + Odds + Calibration (Platt scaling)
  F) Probability Ensemble (D modellerinin ortalamasi)

Kelly Kriteri backtesti:
  - Kalibrasyon oncesi vs sonrasi
  - Farkli EV esikleri denemeleri

Cikti: output/thesis_optimized_analysis/
"""

import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT  = ROOT / "output" / "thesis_optimized_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER  = ["H", "D", "A"]


# -------------------------------------------------------
# Helpers
# -------------------------------------------------------

def multiclass_brier(y_true, proba, labels):
    lbl2i = {l: i for i, l in enumerate(labels)}
    mat = np.zeros((len(y_true), len(labels)))
    for i, l in enumerate(y_true):
        mat[i, lbl2i[l]] = 1.0
    return float(np.mean(np.sum((proba - mat) ** 2, axis=1)))


def multiclass_logloss(y_true, proba, labels, eps=1e-15):
    lbl2i = {l: i for i, l in enumerate(labels)}
    idx = np.array([lbl2i[l] for l in y_true])
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y_true)), idx], eps, 1 - eps))))


def build_preprocessor(num_feats, cat_feats, scale):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(steps), num_feats),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats)],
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


def score_row(label, model_name, y_true, y_pred, proba, is_baseline=False):
    return {
        "Config":    label,
        "Model":     model_name,
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Macro-F1":  round(f1_score(y_true, y_pred, average="macro", labels=CLASS_ORDER), 4),
        "Draw F1":   round(f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None,
                                    zero_division=0)[CLASS_ORDER.index("D")], 4),
        "Home F1":   round(f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None,
                                    zero_division=0)[CLASS_ORDER.index("H")], 4),
        "Away F1":   round(f1_score(y_true, y_pred, labels=CLASS_ORDER, average=None,
                                    zero_division=0)[CLASS_ORDER.index("A")], 4),
        "Log-Loss":  round(multiclass_logloss(y_true, proba, CLASS_ORDER), 4),
        "Brier":     round(multiclass_brier(y_true, proba, CLASS_ORDER), 4),
        "Baseline":  is_baseline,
    }


# -------------------------------------------------------
# Load datasets
# -------------------------------------------------------

def load_enhanced():
    """Enhanced dataset (venue-split + H2H + motivasyon zaten hesapli)."""
    p = ROOT / "enhanced_match_dataset.csv"
    df = pd.read_csv(p)
    df["kickoff_dt"] = pd.to_datetime(df["kickoff_dt"], errors="coerce")
    df["season_id_num"] = pd.to_numeric(df["season_id"], errors="coerce")
    df = df.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    return df


def load_odds():
    """Bet365 odds dataseti."""
    p = ROOT / "thesis_match_dataset_with_bet365.csv"
    df = pd.read_csv(p)
    for col in ["B365H", "B365D", "B365A"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = (df["B365H"] > 0) & (df["B365D"] > 0) & (df["B365A"] > 0)
    df = df.loc[valid, ["match_id", "B365H", "B365D", "B365A"]].copy()
    df["match_id"] = df["match_id"].astype(str)

    # Normalize odds -> implied probabilities
    raw_h = 1.0 / df["B365H"]
    raw_d = 1.0 / df["B365D"]
    raw_a = 1.0 / df["B365A"]
    over  = raw_h + raw_d + raw_a
    df["imp_home"] = raw_h / over
    df["imp_draw"] = raw_d / over
    df["imp_away"] = raw_a / over
    df["overround"] = over

    probs = df[["imp_home", "imp_draw", "imp_away"]].to_numpy()
    sp = np.sort(probs, axis=1)
    df["mkt_fav_strength"] = sp[:, -1]
    df["mkt_top2_gap"]     = sp[:, -1] - sp[:, -2]
    df["mkt_h_a_gap"]      = df["imp_home"] - df["imp_away"]
    df["mkt_h_d_gap"]      = df["imp_home"] - df["imp_draw"]
    df["mkt_entropy"]      = -(probs * np.log(np.clip(probs, 1e-15, 1))).sum(axis=1)
    df["mkt_fav_label"]    = np.array(CLASS_ORDER)[np.argmax(probs, axis=1)]
    return df


# -------------------------------------------------------
# Feature sets
# -------------------------------------------------------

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

NEW_NUM = [
    "home_venue_pts_ema5", "away_venue_pts_ema5", "venue_pts_diff",
    "home_venue_gf_ema5",  "away_venue_gf_ema5",  "venue_gf_diff",
    "home_venue_ga_ema5",  "away_venue_ga_ema5",
    "home_venue_wins_last5", "away_venue_wins_last5", "venue_wins_diff",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_avg_goals",
    "h2h_home_advantage", "h2h_played",
    "home_position", "away_position", "position_diff",
    "home_pts_gap_1st",  "away_pts_gap_1st",
    "home_pts_gap_top4", "away_pts_gap_top4",
    "home_pts_gap_rel",  "away_pts_gap_rel",
    "position_top4_diff",
]

ODDS_NUM = [
    "B365H", "B365D", "B365A",
    "imp_home", "imp_draw", "imp_away", "overround",
    "mkt_fav_strength", "mkt_top2_gap", "mkt_h_a_gap",
    "mkt_h_d_gap", "mkt_entropy",
]

CAT_FEATS = ["league"]

CONFIGS = {
    "A: Base":              BASE_NUM,
    "B: Base+Odds":         BASE_NUM + ODDS_NUM,
    "C: Enhanced":          BASE_NUM + NEW_NUM,
    "D: Enhanced+Odds":     BASE_NUM + NEW_NUM + ODDS_NUM,
}


# -------------------------------------------------------
# Rolling CV
# -------------------------------------------------------

def run_cv(data, num_feats, config_label, calibrate=False):
    X = data[num_feats + CAT_FEATS].copy()
    y = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))

    def make_models():
        return {
            "Logistic Regression": Pipeline([
                ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=True)),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
            ]),
            "Random Forest": Pipeline([
                ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=False)),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
                                               min_samples_leaf=5,
                                               random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            "Gradient Boosting": Pipeline([
                ("pre", build_preprocessor(num_feats, CAT_FEATS, scale=False)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
        }

    metric_rows = []
    all_meta = {}

    for name, model in make_models().items():
        all_true, all_pred, all_proba, meta_list = [], [], [], []

        for fold, (tr, te, test_season) in enumerate(splits, 1):
            X_tr, X_te = X.iloc[tr], X.iloc[te]
            y_tr, y_te = y[tr], y[te]

            if calibrate:
                inner_tscv = TimeSeriesSplit(n_splits=3)
                cal_model = CalibratedClassifierCV(model, cv=inner_tscv, method="sigmoid")
                cal_model.fit(X_tr, y_tr)
                raw = cal_model.predict_proba(X_te)
                try:
                    classes = list(cal_model.calibrated_classifiers_[0].estimator.named_steps["clf"].classes_)
                except Exception:
                    classes = list(CLASS_ORDER)
            else:
                model.fit(X_tr, y_tr)
                raw = model.predict_proba(X_te)
                classes = list(model.named_steps["clf"].classes_)

            ci = [classes.index(c) if c in classes else 0 for c in CLASS_ORDER]
            proba = raw[:, ci]
            pred  = np.array(CLASS_ORDER)[np.argmax(proba, axis=1)]

            all_true.extend(y_te)
            all_pred.extend(pred)
            all_proba.append(proba)

            meta = data.iloc[te][
                ["league", "season_label", "matchday", "kickoff_dt",
                 "home_team", "away_team", "result", "result_label"]
            ].copy()
            for c in ["B365H", "B365D", "B365A", "imp_home", "imp_draw", "imp_away", "mkt_fav_label"]:
                if c in data.columns:
                    meta[c] = data.iloc[te][c].values
            meta["pred"]   = pred
            meta["prob_H"] = proba[:, 0]
            meta["prob_D"] = proba[:, 1]
            meta["prob_A"] = proba[:, 2]
            meta["fold"]   = fold
            meta_list.append(meta)

        proba_mat = np.vstack(all_proba)
        y_arr = np.array(all_true)
        label = config_label + (" (cal)" if calibrate else "")
        metric_rows.append(score_row(label, name, y_arr, np.array(all_pred), proba_mat))
        all_meta[name] = pd.concat(meta_list, ignore_index=True)

    # Home-always baseline
    all_true, all_pred, all_proba = [], [], []
    for tr, te, _ in splits:
        priors = pd.Series(y[tr]).value_counts(normalize=True).reindex(CLASS_ORDER, fill_value=0).to_numpy()
        all_true.extend(y[te]); all_pred.extend(["H"] * len(te))
        all_proba.append(np.tile(priors, (len(te), 1)))
    metric_rows.append(score_row(config_label, "Home-Always Baseline",
                                 np.array(all_true), np.array(all_pred),
                                 np.vstack(all_proba), is_baseline=True))

    return pd.DataFrame(metric_rows), all_meta


# -------------------------------------------------------
# Probability Ensemble
# -------------------------------------------------------

def ensemble_preds(meta_dict):
    """3 modelin probabilitelerini esit agirlikla ortalama."""
    keys = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    dfs  = [meta_dict[k].reset_index(drop=True) for k in keys if k in meta_dict]

    base  = dfs[0][["league", "season_label", "matchday", "kickoff_dt",
                     "home_team", "away_team", "result", "result_label", "fold"]].copy()
    for c in ["B365H", "B365D", "B365A", "imp_home", "imp_draw", "imp_away", "mkt_fav_label"]:
        if c in dfs[0].columns:
            base[c] = dfs[0][c].values

    avg_H = np.mean([d["prob_H"].to_numpy() for d in dfs], axis=0)
    avg_D = np.mean([d["prob_D"].to_numpy() for d in dfs], axis=0)
    avg_A = np.mean([d["prob_A"].to_numpy() for d in dfs], axis=0)

    proba = np.column_stack([avg_H, avg_D, avg_A])
    pred  = np.array(CLASS_ORDER)[np.argmax(proba, axis=1)]

    base["pred"]   = pred
    base["prob_H"] = avg_H
    base["prob_D"] = avg_D
    base["prob_A"] = avg_A

    y_true = base["result_label"].to_numpy()
    row = score_row("D: Enhanced+Odds", "Ensemble (LR+RF+GB)",
                    y_true, pred, proba)
    return row, base


# -------------------------------------------------------
# Market Favorite Baseline (odds gerekli)
# -------------------------------------------------------

def market_baseline_metrics(data, config_label):
    y = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))

    all_true, all_pred, all_proba = [], [], []
    for _, te, _ in splits:
        fold = data.iloc[te]
        proba = fold[["imp_home", "imp_draw", "imp_away"]].to_numpy()
        pred  = fold["mkt_fav_label"].to_numpy()
        all_true.extend(y[te]); all_pred.extend(pred)
        all_proba.append(proba)

    return score_row(config_label, "Market Favorite Baseline",
                     np.array(all_true), np.array(all_pred),
                     np.vstack(all_proba), is_baseline=True)


# -------------------------------------------------------
# Kelly Criterion Backtest
# -------------------------------------------------------

def kelly_backtest(meta, label, fractional=0.25, min_ev=0.05, initial=1000.0):
    df = meta.dropna(subset=["B365H", "B365D", "B365A"]).copy()
    df = df.sort_values("kickoff_dt").reset_index(drop=True)

    odds_map = {"H": "B365H", "D": "B365D", "A": "B365A"}
    prob_map  = {"H": "prob_H", "D": "prob_D", "A": "prob_A"}

    bankroll = initial
    records  = []

    for _, row in df.iterrows():
        best_ev, best_out, best_o, best_p = -np.inf, None, None, None
        for outcome in CLASS_ORDER:
            o = row[odds_map[outcome]]
            p = row[prob_map[outcome]]
            if o <= 1 or p <= 0:
                continue
            ev = p * (o - 1) - (1 - p)
            if ev > best_ev:
                best_ev, best_out, best_o, best_p = ev, outcome, o, p

        placed, bet_amt, pnl = False, 0.0, 0.0
        if best_ev > min_ev and bankroll > 0:
            kelly_f   = max(0.0, (best_p * (best_o - 1) - (1 - best_p)) / (best_o - 1))
            bet_amt   = min(bankroll * fractional * kelly_f, bankroll * 0.10)
            placed    = True
            pnl       = bet_amt * (best_o - 1) if row["result_label"] == best_out else -bet_amt

        bankroll += pnl
        records.append({
            "kickoff_dt": row["kickoff_dt"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "result": row["result_label"],
            "bet_out": best_out if placed else None,
            "bet_odds": best_o  if placed else None,
            "ev": best_ev       if placed else None,
            "bet_amt": bet_amt, "pnl": pnl,
            "bankroll": bankroll, "placed": placed,
        })

    traj = pd.DataFrame(records)
    placed_df = traj[traj["placed"]]
    won_df    = placed_df[placed_df["pnl"] > 0]
    total_staked = placed_df["bet_amt"].sum()

    summary = {
        "label": label,
        "fractional_kelly": fractional,
        "min_ev_threshold": min_ev,
        "total_matches": len(traj),
        "bets_placed": int(traj["placed"].sum()),
        "bet_rate_pct": round(100 * traj["placed"].mean(), 1),
        "win_rate_pct": round(100 * len(won_df) / max(len(placed_df), 1), 1),
        "total_pnl": round(float(traj["pnl"].sum()), 2),
        "total_staked": round(float(total_staked), 2),
        "final_bankroll": round(float(bankroll), 2),
        "roi_pct": round(100 * float(traj["pnl"].sum()) / max(float(total_staked), 1), 2),
        "max_drawdown_pct": round(100 * (1 - traj["bankroll"].min() / initial), 2),
    }
    return traj, summary


def ev_threshold_sweep(meta, thresholds, fractional=0.25):
    rows = []
    for ev in thresholds:
        _, s = kelly_backtest(meta, label=f"ev>{ev}", fractional=fractional, min_ev=ev)
        rows.append({
            "min_ev": ev,
            "bets": s["bets_placed"],
            "bet_rate%": s["bet_rate_pct"],
            "win_rate%": s["win_rate_pct"],
            "roi%": s["roi_pct"],
            "final_bankroll": s["final_bankroll"],
            "max_dd%": s["max_drawdown_pct"],
        })
    return pd.DataFrame(rows)


# -------------------------------------------------------
# Calibration check
# -------------------------------------------------------

def calibration_summary(meta, n_bins=10):
    rows = []
    for outcome, col in [("H", "prob_H"), ("D", "prob_D"), ("A", "prob_A")]:
        y_bin = (meta["result_label"] == outcome).astype(int).to_numpy()
        proba = meta[col].to_numpy()
        frac_pos, mean_pred = calibration_curve(y_bin, proba, n_bins=n_bins, strategy="uniform")
        # Expected Calibration Error
        ece = float(np.mean(np.abs(frac_pos - mean_pred)))
        rows.append({"Outcome": outcome, "ECE": round(ece, 4),
                     "Mean Predicted Prob": round(mean_pred.mean(), 4),
                     "Mean Actual Freq":    round(frac_pos.mean(), 4)})
    return pd.DataFrame(rows)


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():
    print("=" * 68)
    print("THESIS OPTIMIZED ANALYSIS")
    print("Enhanced + Odds | Kalibrasyon | Ensemble | Kelly Optimizasyonu")
    print("=" * 68)

    # -- Veri --
    print("\n[1/6] Veri yukleniyor...")
    enhanced = load_enhanced()
    odds_df  = load_odds()

    # Merge: enhanced + odds
    enhanced["match_id"] = enhanced["match_id"].astype(str)
    enh_odds = enhanced.merge(odds_df, on="match_id", how="inner")
    enh_odds = enh_odds.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    print(f"  Enhanced dataset   : {len(enhanced):,} mac")
    print(f"  Enhanced+Odds join : {len(enh_odds):,} mac (Bet365 eslesenleri)")

    # -- 4 konfigurasyonu calistir --
    all_metrics = []
    all_meta    = {}

    print("\n[2/6] Dort konfigurasyon CV...")
    feat_sets = {
        "A: Base":          (enhanced, BASE_NUM),
        "B: Base+Odds":     (enh_odds, BASE_NUM + ODDS_NUM),
        "C: Enhanced":      (enhanced, BASE_NUM + NEW_NUM),
        "D: Enhanced+Odds": (enh_odds, BASE_NUM + NEW_NUM + ODDS_NUM),
    }

    for label, (df, feats) in feat_sets.items():
        print(f"  {label}...")
        m, preds = run_cv(df, feats, label)
        all_metrics.append(m)
        all_meta[label] = preds
        # Market baseline sadece odds olan datasetler icin
        if "Odds" in label:
            mkt = market_baseline_metrics(df, label)
            all_metrics.append(pd.DataFrame([mkt]))

    # -- Kalibrasyon (D konfigurasyon uzerinde) --
    print("\n[3/6] Kalibrasyon (Platt scaling, D: Enhanced+Odds)...")
    cal_m, cal_preds = run_cv(enh_odds, BASE_NUM + NEW_NUM + ODDS_NUM,
                              "D: Enhanced+Odds", calibrate=True)
    all_metrics.append(cal_m)
    all_meta["D_calibrated"] = cal_preds

    # -- Ensemble --
    print("\n[4/6] Probability Ensemble (LR+RF+GB ortalama, D konfigurasyonu)...")
    ens_row, ens_meta = ensemble_preds(all_meta["D: Enhanced+Odds"])
    all_metrics.append(pd.DataFrame([ens_row]))
    all_meta["ensemble"] = ens_meta

    # -- Tum metrikler --
    full_metrics = pd.concat(all_metrics, ignore_index=True)
    full_metrics.to_csv(OUT / "all_configs_metrics.csv", index=False)

    print("\n-- SONUC TABLOSU --")
    show_cols = ["Config", "Model", "Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]
    non_base = full_metrics[~full_metrics["Baseline"]]
    print(non_base[show_cols].to_string(index=False))

    print("\n-- BASELINES --")
    base = full_metrics[full_metrics["Baseline"]]
    print(base[show_cols].to_string(index=False))

    # -- En iyi model bul --
    candidates = full_metrics[~full_metrics["Baseline"]].copy()
    best_idx   = candidates["Log-Loss"].idxmin()
    best       = candidates.loc[best_idx]
    print(f"\n** En Dusuk Log-Loss: [{best['Config']}] {best['Model']} "
          f"-> accuracy={best['Accuracy']}, log-loss={best['Log-Loss']} **")

    # -- Kalibrasyon kalitesi (RF D konfigurasyonu) --
    print("\n[5/6] Kalibrasyon kalitesi (RF, D: Enhanced+Odds)...")
    rf_meta = all_meta["D: Enhanced+Odds"].get("Random Forest")
    if rf_meta is not None:
        cal_df = calibration_summary(rf_meta)
        cal_df.to_csv(OUT / "calibration_check.csv", index=False)
        print(cal_df.to_string(index=False))

    # -- Kelly EV esigi tarama --
    print("\n[6/6] Kelly Kriteri -- EV esigi taramasi (RF, D: Enhanced+Odds, f=0.25)...")
    if rf_meta is not None:
        thresholds = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
        sweep = ev_threshold_sweep(rf_meta, thresholds)
        sweep.to_csv(OUT / "kelly_ev_sweep.csv", index=False)
        print(sweep.to_string(index=False))

        # En iyi ROI esigi uzerinde tam backtest
        best_ev = sweep.loc[sweep["roi%"].idxmax(), "min_ev"]
        print(f"\n  En yuksek ROI esigi: min_ev={best_ev}")
        kelly_traj, kelly_sum = kelly_backtest(rf_meta, label=f"RF Enhanced+Odds (ev>{best_ev})",
                                               fractional=0.25, min_ev=best_ev)
        kelly_traj.to_csv(OUT / "kelly_best_trajectory.csv", index=False)
        (OUT / "kelly_best_summary.json").write_text(
            json.dumps(kelly_sum, indent=2, default=str), encoding="utf-8")

        print(f"  Bahis orani   : {kelly_sum['bet_rate_pct']}%")
        print(f"  Kazanma orani : {kelly_sum['win_rate_pct']}%")
        print(f"  ROI           : {kelly_sum['roi_pct']:+.2f}%")
        print(f"  Final bankroll: {kelly_sum['final_bankroll']:.2f} (baslangic: 1000)")
        print(f"  Max drawdown  : {kelly_sum['max_drawdown_pct']:.2f}%")

    # -- Ozet karsilastirma tablosu --
    print("\n-- CONFIG OZETI (RF modeli) --")
    rf_rows = full_metrics[(full_metrics["Model"] == "Random Forest") & (~full_metrics["Baseline"])]
    rf_show = rf_rows[["Config", "Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]]
    print(rf_show.to_string(index=False))
    rf_show.to_csv(OUT / "rf_config_summary.csv", index=False)

    # -- Ensemble ozeti --
    ens_row_df = full_metrics[full_metrics["Model"] == "Ensemble (LR+RF+GB)"]
    print("\n-- ENSEMBLE SONUCU --")
    print(ens_row_df[show_cols].to_string(index=False))

    # -- Genel JSON ozeti --
    summary = {
        "configs_tested": list(feat_sets.keys()) + ["D (calibrated)", "Ensemble"],
        "best_by_log_loss": {
            "config": best["Config"], "model": best["Model"],
            "accuracy": best["Accuracy"], "log_loss": best["Log-Loss"],
            "brier": best["Brier"],
        },
        "rf_progression": rf_show.to_dict(orient="records"),
    }
    if rf_meta is not None:
        summary["kelly_best_ev_threshold"] = float(best_ev)
        summary["kelly_best_roi_pct"] = kelly_sum["roi_pct"]
    (OUT / "optimized_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 68)
    print("CIKTI DOSYALARI (output/thesis_optimized_analysis/):")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}")
    print("=" * 68)


if __name__ == "__main__":
    main()
