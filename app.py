"""
Football Match Outcome Predictor
ITU - Ercan Sahin EFIL & Muhammed Enes KELES, 2026
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
CLASS_ORDER = ["H", "D", "A"]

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
    "home_venue_gf_ema5", "away_venue_gf_ema5", "venue_gf_diff",
    "home_venue_ga_ema5", "away_venue_ga_ema5",
    "home_venue_wins_last5", "away_venue_wins_last5", "venue_wins_diff",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_avg_goals",
    "h2h_home_advantage", "h2h_played",
    "home_position", "away_position", "position_diff",
    "home_pts_gap_1st", "away_pts_gap_1st",
    "home_pts_gap_top4", "away_pts_gap_top4",
    "home_pts_gap_rel", "away_pts_gap_rel",
    "position_top4_diff",
]

# Bookmaker odds features (Bet365 decimal odds + derived implied probabilities)
ODDS_NUM = [
    "B365H", "B365D", "B365A",
    "imp_home", "imp_draw", "imp_away", "overround",
    "mkt_fav_strength", "mkt_top2_gap", "mkt_h_a_gap",
    "mkt_h_d_gap", "mkt_entropy",
]

CAT_FEATS = ["league"]
ALL_NUM = BASE_NUM + NEW_NUM + ODDS_NUM


# ── Startup: precompute league normalization stats ──────────────────────────

def _load_league_stats():
    df = pd.read_csv(ROOT / "enhanced_match_dataset.csv")
    stats = {}
    for league, g in df.groupby("league"):
        vals = pd.concat([
            g["home_starting_xi_value_eur"],
            g["away_starting_xi_value_eur"],
        ]).dropna()
        q1, q3 = vals.quantile([0.25, 0.75])
        iqr = q3 - q1
        stats[league] = {
            "median": float(vals.median()),
            "iqr":    float(iqr) if iqr > 0 else float(vals.std()),
        }
    return stats


LEAGUE_STATS = _load_league_stats()


# ── Domain helpers ───────────────────────────────────────────────────────────

def _robust_norm(xi_eur, league):
    s = LEAGUE_STATS.get(league, {"median": 72e6, "iqr": 120e6})
    return (xi_eur - s["median"]) / s["iqr"]


def _result_pts(r):
    r = str(r).strip().upper()
    if r in ("G", "W", "H"): return 3
    if r in ("B", "D"):      return 1
    return 0


def _ema5(series):
    """EMA(span=5, alpha=1/3, adjust=False) — consistent with pandas ewm used in training."""
    alpha = 1.0 / 3.0
    v = float(series[0])
    for x in series[1:]:
        v = alpha * float(x) + (1 - alpha) * v
    return v


def _matches_stats(matches_newest_first):
    processed = []
    for m in matches_newest_first:
        pts = _result_pts(m.get("result", "M"))
        gf  = float(m.get("gf", 0))
        ga  = float(m.get("ga", 0))
        processed.append({"pts": pts, "gf": gf, "ga": ga})

    oldest_first = list(reversed(processed))

    pts_ema = _ema5([m["pts"] for m in oldest_first])
    gf_ema  = _ema5([m["gf"]  for m in oldest_first])
    ga_ema  = _ema5([m["ga"]  for m in oldest_first])
    gd_ema  = gf_ema - ga_ema

    pts_sum = sum(m["pts"] for m in processed)
    gf_sum  = sum(m["gf"]  for m in processed)
    ga_sum  = sum(m["ga"]  for m in processed)
    gd_sum  = gf_sum - ga_sum
    n       = max(len(processed), 1)

    wins   = sum(1 for m in processed if m["pts"] == 3)
    draws  = sum(1 for m in processed if m["pts"] == 1)
    losses = sum(1 for m in processed if m["pts"] == 0)

    return {
        "pts_ema": pts_ema, "gf_ema": gf_ema, "ga_ema": ga_ema, "gd_ema": gd_ema,
        "pts_sum": pts_sum, "pts_avg": pts_sum / n,
        "gf_sum": gf_sum,   "ga_sum": ga_sum,   "gd_sum": gd_sum,
        "wins": wins, "draws": draws, "losses": losses,
    }



def _h2h_stats(hw, d, aw, total_goals):
    hw, d, aw = int(hw), int(d), int(aw)
    n = max(hw + d + aw, 1)
    return {
        "home_win_rate":   hw / n,
        "draw_rate":       d / n,
        "avg_goals":       float(total_goals) / n,
        "home_advantage":  (hw - aw) / n,
        "played":          min(hw + d + aw, 5),
    }


def _odds_features(b365h, b365d, b365a):
    """Compute bookmaker odds derived features from Bet365 decimal odds."""
    if b365h > 1.0 and b365d > 1.0 and b365a > 1.0:
        raw_h = 1.0 / b365h
        raw_d = 1.0 / b365d
        raw_a = 1.0 / b365a
        overround = raw_h + raw_d + raw_a
        imp_home = raw_h / overround
        imp_draw = raw_d / overround
        imp_away = raw_a / overround

        probs = [imp_home, imp_draw, imp_away]
        sorted_p = sorted(probs)
        mkt_fav_strength = sorted_p[-1]
        mkt_top2_gap = sorted_p[-1] - sorted_p[-2]
        mkt_h_a_gap = imp_home - imp_away
        mkt_h_d_gap = imp_home - imp_draw
        mkt_entropy = -sum(p * np.log(max(p, 1e-15)) for p in probs)

        return {
            "B365H": b365h, "B365D": b365d, "B365A": b365a,
            "imp_home": imp_home, "imp_draw": imp_draw, "imp_away": imp_away,
            "overround": overround,
            "mkt_fav_strength": mkt_fav_strength, "mkt_top2_gap": mkt_top2_gap,
            "mkt_h_a_gap": mkt_h_a_gap, "mkt_h_d_gap": mkt_h_d_gap,
            "mkt_entropy": mkt_entropy,
        }
    else:
        # Neutral / missing odds — use market-uninformative defaults
        return {
            "B365H": np.nan, "B365D": np.nan, "B365A": np.nan,
            "imp_home": 0.45, "imp_draw": 0.27, "imp_away": 0.28,
            "overround": 1.06,
            "mkt_fav_strength": 0.45, "mkt_top2_gap": 0.17,
            "mkt_h_a_gap": 0.17, "mkt_h_d_gap": 0.18,
            "mkt_entropy": 1.08,
        }


# ── Feature vector assembly ──────────────────────────────────────────────────

def compute_features(d):
    league    = str(d.get("league", "premier_league"))
    home_xi   = float(d.get("home_xi_eur", 72e6))
    away_xi   = float(d.get("away_xi_eur", 71e6))
    home_log  = np.log(max(home_xi, 1))
    away_log  = np.log(max(away_xi, 1))
    home_norm = _robust_norm(home_xi, league)
    away_norm = _robust_norm(away_xi, league)

    # ELO ratings sourced from clubelo.com (user input)
    home_elo = float(d.get("home_elo", 1500))
    away_elo = float(d.get("away_elo", 1500))

    hm = _matches_stats(d.get("home_matches", [{"result": "G", "gf": 1, "ga": 1}] * 5))
    am = _matches_stats(d.get("away_matches", [{"result": "G", "gf": 1, "ga": 1}] * 5))

    # Venue-split form: per-match lists (newest first) — proper EMA5, consistent with training.
    # Defaults represent typical home/away profiles (2W-1D-2L and 1W-1D-3L).
    _DEFAULT_HV = [
        {"result": "G", "gf": 2, "ga": 0}, {"result": "G", "gf": 1, "ga": 1},
        {"result": "B", "gf": 1, "ga": 1}, {"result": "M", "gf": 0, "ga": 1},
        {"result": "M", "gf": 1, "ga": 2},
    ]
    _DEFAULT_AV = [
        {"result": "M", "gf": 0, "ga": 1}, {"result": "B", "gf": 1, "ga": 1},
        {"result": "G", "gf": 2, "ga": 0}, {"result": "M", "gf": 0, "ga": 2},
        {"result": "M", "gf": 1, "ga": 2},
    ]
    hv_s = _matches_stats(d.get("home_venue_matches") or _DEFAULT_HV)
    av_s = _matches_stats(d.get("away_venue_matches") or _DEFAULT_AV)

    h2h   = d.get("h2h", {})
    h2h_s = _h2h_stats(h2h.get("hw", 1), h2h.get("d", 1), h2h.get("aw", 1),
                       h2h.get("goals", 8))

    home_pos = int(d.get("home_position", 10))
    away_pos = int(d.get("away_position", 10))
    h_g1st   = float(d.get("home_pts_gap_1st",  -22))
    a_g1st   = float(d.get("away_pts_gap_1st",  -22))
    h_gtop4  = float(d.get("home_pts_gap_top4",  -9))
    a_gtop4  = float(d.get("away_pts_gap_top4",  -9))
    h_grel   = float(d.get("home_pts_gap_rel",     7))
    a_grel   = float(d.get("away_pts_gap_rel",     7))

    home_rest = float(d.get("home_rest_days", 7))
    away_rest = float(d.get("away_rest_days", 7))

    # Bookmaker odds (Bet365) — user provides current pre-match odds
    odds = _odds_features(
        float(d.get("b365h", 0)),
        float(d.get("b365d", 0)),
        float(d.get("b365a", 0)),
    )

    feats = {
        "matchday":          int(d.get("matchday", 19)),
        "season_id_num":     int(d.get("season_id_num", 2024)),
        # squad
        "home_starting_xi_value_eur": home_xi,
        "away_starting_xi_value_eur": away_xi,
        "home_log_xi_value":          home_log,
        "away_log_xi_value":          away_log,
        "home_xi_value_robust_norm":  home_norm,
        "away_xi_value_robust_norm":  away_norm,
        "xi_log_ratio_home_vs_away":  home_log - away_log,
        "xi_robust_norm_diff":        home_norm - away_norm,
        "home_lineup_vs_team_avg_log_xi": 0.0,
        "away_lineup_vs_team_avg_log_xi": 0.0,
        "lineup_vs_team_avg_diff":    0.0,
        # ELO (sourced from clubelo.com)
        "home_elo_pre":  home_elo,
        "away_elo_pre":  away_elo,
        "elo_diff_pre":  home_elo - away_elo,
        # EMA5 form
        "home_points_ema5":      hm["pts_ema"],
        "away_points_ema5":      am["pts_ema"],
        "points_ema_diff":       hm["pts_ema"] - am["pts_ema"],
        "home_goal_diff_ema5":   hm["gd_ema"],
        "away_goal_diff_ema5":   am["gd_ema"],
        "goal_diff_ema_diff":    hm["gd_ema"] - am["gd_ema"],
        "home_goals_for_ema5":   hm["gf_ema"],
        "away_goals_for_ema5":   am["gf_ema"],
        "goals_for_ema_diff":    hm["gf_ema"] - am["gf_ema"],
        "home_goals_against_ema5":  hm["ga_ema"],
        "away_goals_against_ema5":  am["ga_ema"],
        "goals_against_ema_diff":   hm["ga_ema"] - am["ga_ema"],
        # last-5 sums
        "home_points_last5_sum":  hm["pts_sum"],
        "away_points_last5_sum":  am["pts_sum"],
        "points_last5_sum_diff":  hm["pts_sum"] - am["pts_sum"],
        "home_points_last5_avg":  hm["pts_avg"],
        "away_points_last5_avg":  am["pts_avg"],
        "points_last5_avg_diff":  hm["pts_avg"] - am["pts_avg"],
        "home_goal_diff_last5_sum": hm["gd_sum"],
        "away_goal_diff_last5_sum": am["gd_sum"],
        "goal_diff_last5_sum_diff": hm["gd_sum"] - am["gd_sum"],
        "home_goals_for_last5_sum":   hm["gf_sum"],
        "away_goals_for_last5_sum":   am["gf_sum"],
        "goals_for_last5_sum_diff":   hm["gf_sum"] - am["gf_sum"],
        "home_goals_against_last5_sum": hm["ga_sum"],
        "away_goals_against_last5_sum": am["ga_sum"],
        "goals_against_last5_sum_diff": hm["ga_sum"] - am["ga_sum"],
        "home_wins_last5":   hm["wins"],
        "away_wins_last5":   am["wins"],
        "wins_last5_diff":   hm["wins"] - am["wins"],
        "home_draws_last5":  hm["draws"],
        "away_draws_last5":  am["draws"],
        "draws_last5_diff":  hm["draws"] - am["draws"],
        "home_losses_last5": hm["losses"],
        "away_losses_last5": am["losses"],
        "losses_last5_diff": hm["losses"] - am["losses"],
        "home_rest_days": home_rest,
        "away_rest_days": away_rest,
        "rest_days_diff": home_rest - away_rest,
        # venue-split
        "home_venue_pts_ema5": hv_s["pts_ema"],
        "away_venue_pts_ema5": av_s["pts_ema"],
        "venue_pts_diff":      hv_s["pts_ema"] - av_s["pts_ema"],
        "home_venue_gf_ema5":  hv_s["gf_ema"],
        "away_venue_gf_ema5":  av_s["gf_ema"],
        "venue_gf_diff":       hv_s["gf_ema"] - av_s["gf_ema"],
        "home_venue_ga_ema5":  hv_s["ga_ema"],
        "away_venue_ga_ema5":  av_s["ga_ema"],
        "home_venue_wins_last5": hv_s["wins"],
        "away_venue_wins_last5": av_s["wins"],
        "venue_wins_diff":       hv_s["wins"] - av_s["wins"],
        # H2H
        "h2h_home_win_rate":  h2h_s["home_win_rate"],
        "h2h_draw_rate":      h2h_s["draw_rate"],
        "h2h_avg_goals":      h2h_s["avg_goals"],
        "h2h_home_advantage": h2h_s["home_advantage"],
        "h2h_played":         h2h_s["played"],
        # league table
        "home_position":  home_pos,
        "away_position":  away_pos,
        "position_diff":  home_pos - away_pos,
        "home_pts_gap_1st":   h_g1st,
        "away_pts_gap_1st":   a_g1st,
        "home_pts_gap_top4":  h_gtop4,
        "away_pts_gap_top4":  a_gtop4,
        "home_pts_gap_rel":   h_grel,
        "away_pts_gap_rel":   a_grel,
        "position_top4_diff": h_gtop4 - a_gtop4,
        # bookmaker odds
        **odds,
        # categorical
        "league": league,
    }

    return feats, hm, am, hv_s, av_s, h2h_s, home_xi, away_xi, home_elo, away_elo


def build_insights(hm, am, hv_s, av_s, h2h_s, home_xi, away_xi, home_elo, away_elo):
    elo_diff  = home_elo - away_elo
    xi_ratio  = home_xi / max(away_xi, 1)
    form_diff = hm["pts_ema"] - am["pts_ema"]
    vn_diff   = hv_s["pts_ema"] - av_s["pts_ema"]

    def adv(v, threshold=0.05):
        if v > threshold:  return "home"
        if v < -threshold: return "away"
        return "equal"

    return {
        "elo_diff":          round(elo_diff, 0),
        "elo_advantage":     adv(elo_diff, 20),
        "home_elo":          home_elo,
        "away_elo":          away_elo,
        "xi_ratio":          round(xi_ratio, 2),
        "home_xi_m":         round(home_xi / 1e6, 1),
        "away_xi_m":         round(away_xi / 1e6, 1),
        "squad_advantage":   adv(home_xi - away_xi, away_xi * 0.1),
        "home_pts_ema":      round(hm["pts_ema"], 2),
        "away_pts_ema":      round(am["pts_ema"], 2),
        "form_advantage":    adv(form_diff, 0.2),
        "home_form_record":  f"{hm['wins']}G {hm['draws']}B {hm['losses']}M",
        "away_form_record":  f"{am['wins']}G {am['draws']}B {am['losses']}M",
        "home_venue_pts":    round(hv_s["pts_ema"], 2),
        "away_venue_pts":    round(av_s["pts_ema"], 2),
        "venue_advantage":   adv(vn_diff, 0.2),
        "h2h_home_win_pct":  round(h2h_s["home_win_rate"] * 100, 0),
        "h2h_draw_pct":      round(h2h_s["draw_rate"] * 100, 0),
        "h2h_away_win_pct":  round(max(0.0, 1 - h2h_s["home_win_rate"] - h2h_s["draw_rate"]) * 100, 0),
        "h2h_advantage":     adv(h2h_s["home_advantage"], 0.15),
        "h2h_played":        h2h_s["played"],
    }


# ── Model loading ────────────────────────────────────────────────────────────

def _build_pipeline():
    return Pipeline([
        ("pre", ColumnTransformer(
            [("num", SimpleImputer(strategy="median"), ALL_NUM),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATS)],
            remainder="drop",
        )),
        ("clf", RandomForestClassifier(
            # GridSearchCV-optimized hyperparameters (Section 5.3)
            n_estimators=400, max_depth=12, min_samples_leaf=3,
            class_weight="balanced",
            random_state=42, n_jobs=-1,
        )),
    ])


def _train_and_save():
    print("[INFO] Model egitiliyor (class_weight=balanced + CalibratedClassifierCV)...")

    # Load enhanced dataset
    enh = pd.read_csv(ROOT / "enhanced_match_dataset.csv")
    enh["season_id_num"] = pd.to_numeric(enh["season_id"], errors="coerce")
    enh["match_id"] = enh["match_id"].astype(str)

    # Merge with Bet365 odds
    odds_path = ROOT / "thesis_match_dataset_with_bet365.csv"
    if odds_path.exists():
        odds = pd.read_csv(odds_path, low_memory=False)
        for c in ["B365H", "B365D", "B365A"]:
            odds[c] = pd.to_numeric(odds[c], errors="coerce")
        valid = (odds["B365H"] > 0) & (odds["B365D"] > 0) & (odds["B365A"] > 0)
        odds = odds.loc[valid, ["match_id", "B365H", "B365D", "B365A"]].copy()
        odds["match_id"] = odds["match_id"].astype(str)

        raw_h = 1.0 / odds["B365H"]
        raw_d = 1.0 / odds["B365D"]
        raw_a = 1.0 / odds["B365A"]
        over  = raw_h + raw_d + raw_a
        odds["imp_home"] = raw_h / over
        odds["imp_draw"] = raw_d / over
        odds["imp_away"] = raw_a / over
        odds["overround"] = over
        probs = odds[["imp_home", "imp_draw", "imp_away"]].to_numpy()
        sp = np.sort(probs, axis=1)
        odds["mkt_fav_strength"] = sp[:, -1]
        odds["mkt_top2_gap"] = sp[:, -1] - sp[:, -2]
        odds["mkt_h_a_gap"] = odds["imp_home"] - odds["imp_away"]
        odds["mkt_h_d_gap"] = odds["imp_home"] - odds["imp_draw"]
        odds["mkt_entropy"] = -(probs * np.log(np.clip(probs, 1e-15, 1.0))).sum(axis=1)

        df = enh.merge(odds, on="match_id", how="inner")
        print(f"[INFO] Enhanced+Odds: {len(df):,} mac")
    else:
        df = enh
        for col in ODDS_NUM:
            df[col] = np.nan
        print("[INFO] Odds dosyasi bulunamadi — odds ozellikleri NaN olarak ayarlandi")

    df = df.sort_values(["kickoff_dt", "match_id"]).reset_index(drop=True)

    # Only keep rows where ALL_NUM columns exist; fill missing with NaN
    for col in ALL_NUM:
        if col not in df.columns:
            df[col] = np.nan

    X = df[ALL_NUM + CAT_FEATS]
    y = df["result_label"].to_numpy()

    # CalibratedClassifierCV with inner TimeSeriesSplit(3) — Section 4.5.2 / 5.4.3
    base = _build_pipeline()
    inner_cv = TimeSeriesSplit(n_splits=3)
    model = CalibratedClassifierCV(base, cv=inner_cv, method="sigmoid")
    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"[INFO] Model kaydedildi (kalibre, odds dahil): {MODEL_PATH}")
    return model


def _load_or_train():
    if MODEL_PATH.exists():
        print("[INFO] Kaydedilmis model yukleniyor...")
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return _train_and_save()


# ── Flask ────────────────────────────────────────────────────────────────────

app   = Flask(__name__)
MODEL = _load_or_train()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(force=True)
        feats, hm, am, hv_s, av_s, h2h_s, home_xi, away_xi, home_elo, away_elo = compute_features(d)

        X       = pd.DataFrame([feats])
        raw     = MODEL.predict_proba(X)
        classes = list(MODEL.classes_)
        ci      = [classes.index(c) if c in classes else 0 for c in CLASS_ORDER]
        proba   = raw[0, ci]

        insights = build_insights(hm, am, hv_s, av_s, h2h_s, home_xi, away_xi, home_elo, away_elo)

        return jsonify({
            "home_win":   round(float(proba[0]) * 100, 1),
            "draw":       round(float(proba[1]) * 100, 1),
            "away_win":   round(float(proba[2]) * 100, 1),
            "prediction": CLASS_ORDER[int(np.argmax(proba))],
            "insights":   insights,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5001, host="0.0.0.0")
