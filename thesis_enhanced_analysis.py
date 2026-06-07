"""
Thesis ENHANCED Analysis
"Implementing Machine Learning And Optimization on Sport Analytics"
ITU - Ercan Sahin EFIL & Muhammed Enes KELES, 2026

Yeni ozellikler (kolay kategori):
  1. Ev/Deplasman ayri form (venue-split EMA)
  2. H2H (head-to-head gecmis)
  3. Motivasyon proxy'leri (lig pozisyonu, serilik fark)

Karsilastirma: base model vs enhanced model
Cikti: output/thesis_enhanced_analysis/
"""

import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "thesis_enhanced_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER = ["H", "D", "A"]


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


# -------------------------------------------------------
# Load base dataset
# -------------------------------------------------------

def load_base():
    path = ROOT / "thesis_match_dataset.csv"
    df = pd.read_csv(path)
    df["kickoff_dt"] = pd.to_datetime(df["kickoff_dt"], errors="coerce")
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")
    df["season_id_num"] = pd.to_numeric(df["season_id"], errors="coerce")
    df = df.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    return df


# -------------------------------------------------------
# NEW FEATURE 1: Venue-split form (ev/deplasman ayri EMA)
# -------------------------------------------------------

def add_venue_split_form(matches):
    """
    Her takim icin EMA'yi sadece EV maclarindan ve sadece DEPLASMAN
    maclarindan ayri hesaplar. Mevcut EMA tum maclar uzeriinden.
    """
    matches = matches.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)

    home_ev = matches[["league", "season_id_num", "matchday", "match_id", "home_team",
                        "home_goals", "away_goals"]].copy()
    home_ev["team"] = home_ev["home_team"]
    home_ev["venue"] = "home"
    home_ev["gf"] = home_ev["home_goals"]
    home_ev["ga"] = home_ev["away_goals"]
    home_ev["pts"] = np.where(home_ev["gf"] > home_ev["ga"], 3,
                     np.where(home_ev["gf"] == home_ev["ga"], 1, 0))

    away_ev = matches[["league", "season_id_num", "matchday", "match_id", "away_team",
                        "home_goals", "away_goals"]].copy()
    away_ev["team"] = away_ev["away_team"]
    away_ev["venue"] = "away"
    away_ev["gf"] = away_ev["away_goals"]
    away_ev["ga"] = away_ev["home_goals"]
    away_ev["pts"] = np.where(away_ev["gf"] > away_ev["ga"], 3,
                     np.where(away_ev["gf"] == away_ev["ga"], 1, 0))

    cols = ["league", "season_id_num", "matchday", "match_id", "team", "venue", "gf", "ga", "pts"]
    events = pd.concat([home_ev[cols], away_ev[cols]], ignore_index=True)
    events = events.sort_values(["league", "team", "season_id_num", "matchday", "match_id"])

    home_res, away_res = [], []

    for (league, team), grp in events.groupby(["league", "team"]):
        grp = grp.sort_values(["season_id_num", "matchday", "match_id"]).copy()

        hg = grp[grp["venue"] == "home"].copy()
        if len(hg) > 0:
            prev_pts  = hg["pts"].shift(1)
            prev_gf   = hg["gf"].shift(1)
            prev_ga   = hg["ga"].shift(1)
            hg["hv_pts_ema5"]   = prev_pts.ewm(span=5, adjust=False, min_periods=1).mean()
            hg["hv_gf_ema5"]    = prev_gf.ewm(span=5, adjust=False, min_periods=1).mean()
            hg["hv_ga_ema5"]    = prev_ga.ewm(span=5, adjust=False, min_periods=1).mean()
            hg["hv_wins_last5"] = (prev_pts == 3).rolling(5, min_periods=1).sum()
            home_res.append(hg[["match_id", "team",
                                 "hv_pts_ema5", "hv_gf_ema5", "hv_ga_ema5", "hv_wins_last5"]])

        ag = grp[grp["venue"] == "away"].copy()
        if len(ag) > 0:
            prev_pts  = ag["pts"].shift(1)
            prev_gf   = ag["gf"].shift(1)
            prev_ga   = ag["ga"].shift(1)
            ag["av_pts_ema5"]   = prev_pts.ewm(span=5, adjust=False, min_periods=1).mean()
            ag["av_gf_ema5"]    = prev_gf.ewm(span=5, adjust=False, min_periods=1).mean()
            ag["av_ga_ema5"]    = prev_ga.ewm(span=5, adjust=False, min_periods=1).mean()
            ag["av_wins_last5"] = (prev_pts == 3).rolling(5, min_periods=1).sum()
            away_res.append(ag[["match_id", "team",
                                 "av_pts_ema5", "av_gf_ema5", "av_ga_ema5", "av_wins_last5"]])

    home_df = pd.concat(home_res, ignore_index=True).rename(columns={
        "team": "home_team",
        "hv_pts_ema5": "home_venue_pts_ema5",
        "hv_gf_ema5":  "home_venue_gf_ema5",
        "hv_ga_ema5":  "home_venue_ga_ema5",
        "hv_wins_last5": "home_venue_wins_last5",
    })
    away_df = pd.concat(away_res, ignore_index=True).rename(columns={
        "team": "away_team",
        "av_pts_ema5": "away_venue_pts_ema5",
        "av_gf_ema5":  "away_venue_gf_ema5",
        "av_ga_ema5":  "away_venue_ga_ema5",
        "av_wins_last5": "away_venue_wins_last5",
    })

    matches = matches.merge(home_df, on=["match_id", "home_team"], how="left")
    matches = matches.merge(away_df, on=["match_id", "away_team"], how="left")

    matches["venue_pts_diff"]  = matches["home_venue_pts_ema5"] - matches["away_venue_pts_ema5"]
    matches["venue_gf_diff"]   = matches["home_venue_gf_ema5"]  - matches["away_venue_gf_ema5"]
    matches["venue_wins_diff"] = matches["home_venue_wins_last5"] - matches["away_venue_wins_last5"]

    print(f"  Venue-split form: {matches['home_venue_pts_ema5'].notna().sum():,} / {len(matches):,} dolu")
    return matches


# -------------------------------------------------------
# NEW FEATURE 2: H2H (Head-to-Head)
# -------------------------------------------------------

def add_h2h_features(matches):
    """
    Her mac icin, bu iki takim arasindaki son 5 karsilasmayi kullanarak:
      - Ev sahibinin kazanma orani
      - Beraberlik orani
      - Ortalama toplam gol
    """
    matches = matches.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    history = defaultdict(list)
    rows = []

    for _, row in matches.iterrows():
        league = row["league"]
        ht, at = row["home_team"], row["away_team"]
        key = (league, tuple(sorted([ht, at])))
        prev = history[key][-5:]
        n = len(prev)

        if n == 0:
            rows.append({
                "match_id": row["match_id"],
                "h2h_home_win_rate": np.nan,
                "h2h_draw_rate":     np.nan,
                "h2h_avg_goals":     np.nan,
                "h2h_home_advantage": np.nan,
                "h2h_played":        0,
            })
        else:
            hw = sum(1 for r in prev
                     if (r["ht"] == ht and r["rl"] == "H")
                     or (r["at"] == ht and r["rl"] == "A"))
            dr = sum(1 for r in prev if r["rl"] == "D")
            rows.append({
                "match_id": row["match_id"],
                "h2h_home_win_rate": hw / n,
                "h2h_draw_rate":     dr / n,
                "h2h_avg_goals":     np.mean([r["hg"] + r["ag"] for r in prev]),
                "h2h_home_advantage": (hw - (n - hw - dr)) / n,  # -1..+1
                "h2h_played":        n,
            })

        history[key].append({
            "ht": ht, "at": at,
            "hg": row["home_goals"], "ag": row["away_goals"],
            "rl": row["result_label"],
        })

    h2h_df = pd.DataFrame(rows)
    matches = matches.merge(h2h_df, on="match_id", how="left")
    print(f"  H2H: {(matches['h2h_played'] > 0).sum():,} / {len(matches):,} mac gecmis bilgiye sahip")
    return matches


# -------------------------------------------------------
# NEW FEATURE 3: Motivasyon / Lig Pozisyonu
# -------------------------------------------------------

def add_motivation_features(matches):
    """
    Her mac icin mactan ONCE hesaplanan canli lig tablosu:
      - Pozisyon (1 = lider)
      - Lidere puan farki
      - Top4'e puan farki (Avrupa)
      - Kumedusme hattina puan farki
    """
    matches = matches.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    all_rows = []

    for (league, season), sg in matches.groupby(["league", "season_label"]):
        sg = sg.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
        pts = defaultdict(int)
        gd  = defaultdict(int)

        for _, row in sg.iterrows():
            ht, at = row["home_team"], row["away_team"]
            _ = pts[ht]; _ = pts[at]  # initialize

            standings = sorted(pts, key=lambda t: (-pts[t], -gd[t]))
            pos_map = {t: i + 1 for i, t in enumerate(standings)}
            n = len(standings)

            top1_pts = pts[standings[0]]   if n >= 1 else 0
            top4_pts = pts[standings[3]]   if n >= 4 else top1_pts
            rel_idx  = max(0, n - 3)
            rel_pts  = pts[standings[rel_idx]] if n > rel_idx else 0

            all_rows.append({
                "match_id": row["match_id"],
                "home_position":         pos_map.get(ht, n),
                "away_position":         pos_map.get(at, n),
                "position_diff":         pos_map.get(ht, n) - pos_map.get(at, n),
                "home_pts_gap_1st":      pts[ht] - top1_pts,
                "away_pts_gap_1st":      pts[at] - top1_pts,
                "home_pts_gap_top4":     pts[ht] - top4_pts,
                "away_pts_gap_top4":     pts[at] - top4_pts,
                "home_pts_gap_rel":      pts[ht] - rel_pts,
                "away_pts_gap_rel":      pts[at] - rel_pts,
                "position_top4_diff":    (pts[ht] - top4_pts) - (pts[at] - top4_pts),
                "position_rel_diff":     (pts[ht] - rel_pts)  - (pts[at] - rel_pts),
            })

            hg, ag = int(row["home_goals"]), int(row["away_goals"])
            if hg > ag:   pts[ht] += 3
            elif hg == ag: pts[ht] += 1; pts[at] += 1
            else:          pts[at] += 3
            gd[ht] += hg - ag
            gd[at] += ag - hg

    motiv_df = pd.DataFrame(all_rows)
    matches = matches.merge(motiv_df, on="match_id", how="left")
    print(f"  Motivasyon: {matches['home_position'].notna().sum():,} / {len(matches):,} dolu")
    return matches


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
    # Venue-split form
    "home_venue_pts_ema5", "away_venue_pts_ema5", "venue_pts_diff",
    "home_venue_gf_ema5",  "away_venue_gf_ema5",  "venue_gf_diff",
    "home_venue_ga_ema5",  "away_venue_ga_ema5",
    "home_venue_wins_last5", "away_venue_wins_last5", "venue_wins_diff",
    # H2H
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_avg_goals",
    "h2h_home_advantage", "h2h_played",
    # Motivasyon
    "home_position", "away_position", "position_diff",
    "home_pts_gap_1st",  "away_pts_gap_1st",
    "home_pts_gap_top4", "away_pts_gap_top4",
    "home_pts_gap_rel",  "away_pts_gap_rel",
    "position_top4_diff",
]

CAT_FEATS = ["league"]


# -------------------------------------------------------
# CV evaluation
# -------------------------------------------------------

def run_cv(data, num_feats, label):
    X = data[num_feats + CAT_FEATS].copy()
    y = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))

    model_defs = {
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
    all_preds = {}

    for name, model in model_defs.items():
        all_true, all_pred, all_proba, meta_parts = [], [], [], []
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

            meta = data.iloc[te][
                ["league", "season_label", "matchday", "kickoff_dt",
                 "home_team", "away_team", "result", "result_label"]
            ].copy()
            meta["pred"] = pred
            meta["prob_H"] = proba[:, 0]
            meta["prob_D"] = proba[:, 1]
            meta["prob_A"] = proba[:, 2]
            meta["fold"] = fold
            meta_parts.append(meta)

        proba_mat = np.vstack(all_proba)
        y_arr = np.array(all_true)
        metric_rows.append({
            "Config": label, "Model": name,
            "Accuracy":    round(accuracy_score(y_arr, all_pred), 4),
            "Macro-F1":    round(f1_score(y_arr, all_pred, average="macro", labels=CLASS_ORDER), 4),
            "Draw F1":     round(f1_score(y_arr, all_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("D")], 4),
            "Home F1":     round(f1_score(y_arr, all_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("H")], 4),
            "Away F1":     round(f1_score(y_arr, all_pred, labels=CLASS_ORDER, average=None)[CLASS_ORDER.index("A")], 4),
            "Log-Loss":    round(multiclass_logloss(y_arr, proba_mat, CLASS_ORDER), 4),
            "Brier":       round(multiclass_brier(y_arr, proba_mat, CLASS_ORDER), 4),
            "Is Baseline": False,
        })
        all_preds[name] = pd.concat(meta_parts, ignore_index=True)

    # Home-always baseline
    all_true, all_pred, all_proba = [], [], []
    for tr, te, _ in splits:
        priors = pd.Series(y[tr]).value_counts(normalize=True).reindex(CLASS_ORDER, fill_value=0).to_numpy()
        all_true.extend(y[te])
        all_pred.extend(["H"] * len(te))
        all_proba.append(np.tile(priors, (len(te), 1)))
    proba_mat = np.vstack(all_proba)
    y_arr = np.array(all_true)
    metric_rows.append({
        "Config": label, "Model": "Home-Always Baseline",
        "Accuracy":    round(accuracy_score(y_arr, all_pred), 4),
        "Macro-F1":    round(f1_score(y_arr, all_pred, average="macro", labels=CLASS_ORDER), 4),
        "Draw F1":     0.0, "Home F1": round(f1_score(y_arr, all_pred, average="micro", labels=["H"]), 4),
        "Away F1":     0.0,
        "Log-Loss":    round(multiclass_logloss(y_arr, proba_mat, CLASS_ORDER), 4),
        "Brier":       round(multiclass_brier(y_arr, proba_mat, CLASS_ORDER), 4),
        "Is Baseline": True,
    })

    return pd.DataFrame(metric_rows), all_preds


# -------------------------------------------------------
# Per-league breakdown
# -------------------------------------------------------

def league_breakdown(preds_dict, label):
    rows = []
    for model_name, meta in preds_dict.items():
        for league, grp in meta.groupby("league"):
            yt = grp["result_label"].to_numpy()
            yp = grp["pred"].to_numpy()
            rows.append({
                "Config": label,
                "Model": model_name,
                "League": league.replace("_", " ").title(),
                "Matches": len(grp),
                "Accuracy": round(accuracy_score(yt, yp), 4),
                "Draw F1":  round(f1_score(yt, yp, labels=CLASS_ORDER, average=None,
                                           zero_division=0)[CLASS_ORDER.index("D")], 4),
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------
# Feature importance comparison
# -------------------------------------------------------

def top_features(data, num_feats, top_n=25):
    from sklearn.ensemble import RandomForestClassifier as RFC
    X = data[num_feats + CAT_FEATS].copy()
    y = data["result_label"].to_numpy()
    pre = build_preprocessor(num_feats, CAT_FEATS, scale=False)
    pre.fit(X, y)
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CAT_FEATS))
    feat_names = num_feats + cat_names
    rf = RFC(n_estimators=200, max_depth=10, min_samples_leaf=5,
             random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(pre.transform(X), y)
    df = pd.DataFrame({"Feature": feat_names, "Importance": rf.feature_importances_})
    df = df.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    df["Importance"] = df["Importance"].round(5)
    return df


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():
    print("=" * 65)
    print("THESIS ENHANCED ANALYSIS  -- Yeni ozellikler eklendi")
    print("(1) Venue-split form  (2) H2H  (3) Motivasyon / Lig pozisyonu")
    print("=" * 65)

    # -- Veri yukle --
    print("\n[1/6] Veri yukleniyor...")
    data = load_base()
    print(f"  {len(data):,} mac, {data['league'].nunique()} lig")

    # -- Yeni ozellikler ekle --
    print("\n[2/6] Yeni ozellikler hesaplaniyor...")
    data = add_venue_split_form(data)
    data = add_h2h_features(data)
    data = add_motivation_features(data)

    # Dataset kaydet (hem output dizinine hem root'a)
    data.to_csv(OUT / "enhanced_match_dataset.csv", index=False)
    data.to_csv(ROOT / "enhanced_match_dataset.csv", index=False)
    print(f"  Enhanced dataset: {data.shape[1]} sutun (base: {len(BASE_NUM)+len(CAT_FEATS)+2})")

    # -- BASE model CV --
    print("\n[3/6] BASE model CV (mevcut ozellikler)...")
    base_metrics, base_preds = run_cv(data, BASE_NUM, label="Base")
    print(base_metrics[["Config", "Model", "Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]].to_string(index=False))

    # -- ENHANCED model CV --
    print("\n[4/6] ENHANCED model CV (+venue-split, +H2H, +motivasyon)...")
    enh_metrics, enh_preds = run_cv(data, BASE_NUM + NEW_NUM, label="Enhanced")
    print(enh_metrics[["Config", "Model", "Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]].to_string(index=False))

    # -- Karsilastirma tablosu --
    print("\n[5/6] Delta analizi (Enhanced - Base), sadece ML modelleri...")
    all_metrics = pd.concat([base_metrics, enh_metrics], ignore_index=True)
    all_metrics.to_csv(OUT / "model_comparison.csv", index=False)

    non_base = all_metrics[~all_metrics["Is Baseline"]].copy()
    pivot = non_base.pivot(index="Model", columns="Config",
                            values=["Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"])

    delta_rows = []
    for model in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        if model not in pivot.index:
            continue
        row = {"Model": model}
        for metric in ["Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]:
            b = pivot.loc[model, (metric, "Base")]
            e = pivot.loc[model, (metric, "Enhanced")]
            d = e - b
            row[f"{metric} (Base)"] = round(b, 4)
            row[f"{metric} (Enh)"]  = round(e, 4)
            row[f"Delta {metric}"]  = round(d, 4)
        delta_rows.append(row)

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(OUT / "delta_analysis.csv", index=False)

    print("\nModel         | Accuracy    | Macro-F1    | Draw F1     | Log-Loss    | Brier")
    print("-" * 90)
    for _, r in delta_df.iterrows():
        print(f"{r['Model']:<22}| "
              f"{r['Accuracy (Base)']:.4f}->{r['Accuracy (Enh)']:.4f} ({r['Delta Accuracy']:+.4f}) | "
              f"{r['Macro-F1 (Base)']:.4f}->{r['Macro-F1 (Enh)']:.4f} ({r['Delta Macro-F1']:+.4f}) | "
              f"{r['Draw F1 (Base)']:.4f}->{r['Draw F1 (Enh)']:.4f} ({r['Delta Draw F1']:+.4f}) | "
              f"{r['Log-Loss (Base)']:.4f}->{r['Log-Loss (Enh)']:.4f} ({r['Delta Log-Loss']:+.4f}) | "
              f"{r['Brier (Base)']:.4f}->{r['Brier (Enh)']:.4f} ({r['Delta Brier']:+.4f})")

    # -- Feature importance --
    print("\n[6/6] Feature importance -- Enhanced model (top 25)...")
    fi_df = top_features(data, BASE_NUM + NEW_NUM, top_n=25)
    fi_df.to_csv(OUT / "feature_importance_enhanced.csv", index=False)
    new_in_top = fi_df[fi_df["Feature"].isin(NEW_NUM)]
    print(f"  Yeni ozelliklerden top25'te: {len(new_in_top)}/{len(NEW_NUM)}")
    for _, r in new_in_top.iterrows():
        print(f"    #{int(r['Rank']):2d}  {r['Feature']:<35} {r['Importance']:.5f}")

    # -- Lig breakdown --
    base_league  = league_breakdown(base_preds,  "Base")
    enh_league   = league_breakdown(enh_preds,   "Enhanced")
    all_league = pd.concat([base_league, enh_league], ignore_index=True)
    all_league.to_csv(OUT / "league_breakdown.csv", index=False)

    # -- Summary JSON --
    rf_base = base_metrics[base_metrics["Model"] == "Random Forest"].iloc[0]
    rf_enh  = enh_metrics[enh_metrics["Model"] == "Random Forest"].iloc[0]
    summary = {
        "new_features_added": NEW_NUM,
        "n_new_features": len(NEW_NUM),
        "random_forest": {
            "base": {k: rf_base[k] for k in ["Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]},
            "enhanced": {k: rf_enh[k] for k in ["Accuracy", "Macro-F1", "Draw F1", "Log-Loss", "Brier"]},
            "delta_accuracy": round(float(rf_enh["Accuracy"] - rf_base["Accuracy"]), 4),
            "delta_macro_f1": round(float(rf_enh["Macro-F1"] - rf_base["Macro-F1"]), 4),
            "delta_draw_f1":  round(float(rf_enh["Draw F1"]  - rf_base["Draw F1"]),  4),
            "delta_logloss":  round(float(rf_enh["Log-Loss"] - rf_base["Log-Loss"]), 4),
        },
        "new_features_in_top25": fi_df[fi_df["Feature"].isin(NEW_NUM)][["Rank", "Feature", "Importance"]].to_dict(orient="records"),
    }
    (OUT / "enhanced_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("CIKTI DOSYALARI (output/thesis_enhanced_analysis/):")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}")
    print("=" * 65)
    print("Tamamlandi.")


if __name__ == "__main__":
    main()
