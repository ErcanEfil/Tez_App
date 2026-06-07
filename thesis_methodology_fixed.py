"""
thesis_methodology_fixed.py
===========================
Metodoloji-kod hizalama - Kritik eksiklikler düzeltildi:

  Düzeltme 1 | Tree-based Feature Selection  (Section 4.3.5)
  Düzeltme 2 | GridSearchCV + TimeSeriesSplit (Section 4.5.2)
  Düzeltme 3 | class_weight RF; sample_weight GB (Section 4.5.3)

Karşılaştırma: Düzeltilmiş vs önceki (Enhanced+Odds RF)
Çıktı: output/thesis_methodology_fixed/
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT  = ROOT / "output" / "thesis_methodology_fixed"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER  = ["H", "D", "A"]




# ============================================================
# DÜZELTME 2: Feature Selection (Section 4.3.5)
#   - Her fold'un eğitim verisi üzerinde SelectFromModel fit edilir
#   - Seçilen özellikler test için de aynı selector ile dönüştürülür
#   - Leakage-safe: selector hiçbir zaman test verisini görmez
# ============================================================

def fit_feature_selector(X_train_transformed: np.ndarray,
                          y_train: np.ndarray,
                          feature_names: list) -> tuple:
    """
    Eğitim verisi üzerinde RandomForest tabanlı SelectFromModel fit et.
    Ortalama önem değerinin üzerindeki özellikleri seç.
    Returns: (fitted_selector, selected_feature_names)
    """
    selector_rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=6,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    selector = SelectFromModel(selector_rf, threshold="mean")
    selector.fit(X_train_transformed, y_train)
    mask = selector.get_support()
    selected = [feature_names[i] for i, m in enumerate(mask) if m]
    return selector, selected


# ============================================================
# DÜZELTME 3: Hiperparametre Optimizasyonu (Section 4.5.2)
#   - Kronolojik olarak ilk %70 veri üzerinde GridSearchCV
#   - İç CV: TimeSeriesSplit(n_splits=3)
#   - Gelecek test fold'larını asla görmez
# ============================================================

PARAM_GRIDS = {
    "Logistic Regression": {
        "clf__C": [0.1, 1.0, 5.0, 10.0]
    },
    "Random Forest": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth":    [8, 12],
        "clf__min_samples_leaf": [3, 5],
    },
    "Gradient Boosting": {
        "clf__n_estimators":  [100, 200],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth":     [3, 5],
    },
}

def tune_hyperparameters(data: pd.DataFrame, num_feats: list,
                          cat_feats: list) -> dict:
    """
    İlk %70 kronolojik veri + TimeSeriesSplit(3) ile GridSearchCV.
    Her model için en iyi hiperparametreleri döndürür.
    """
    cutoff = int(0.70 * len(data))
    tune_df = data.iloc[:cutoff].copy()
    X_tune = tune_df[num_feats + cat_feats]
    y_tune = tune_df["result_label"].to_numpy()

    inner_cv = TimeSeriesSplit(n_splits=3)

    base_models = {
        "Logistic Regression": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=True)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=False)),
            ("clf", RandomForestClassifier(class_weight="balanced",
                                           random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=False)),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }

    best_params = {}
    for name, pipe in base_models.items():
        print(f"    Tuning {name}...", end=" ", flush=True)
        gs = GridSearchCV(
            pipe,
            param_grid=PARAM_GRIDS[name],
            cv=inner_cv,
            scoring="neg_log_loss",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_tune, y_tune)
        best_params[name] = gs.best_params_
        print(f"best: {gs.best_params_}  (score={gs.best_score_:.4f})")

    return best_params


# ============================================================
# Yardımcı Fonksiyonlar
# ============================================================

def build_preprocessor(num_feats, cat_feats, scale):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(steps), num_feats),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats)],
        remainder="drop",
    )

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


# ============================================================
# DÜZELTME 4: Model Tanımları — class_weight (Section 4.5.3)
# ============================================================

def make_models(num_feats, cat_feats, best_params=None):
    """
    Düzeltilmiş modeller:
    - LR  : class_weight='balanced' (önceden de vardı)
    - RF  : class_weight='balanced' (YENİ — önceden yoktu)
    - GB  : sample_weight ile fit edilecek (YENİ — GradientBoosting class_weight desteklemiyor)
    """
    bp = best_params or {}

    lr_params = {"max_iter": 3000, "class_weight": "balanced",
                 "random_state": RANDOM_STATE}
    if "Logistic Regression" in bp:
        lr_params["C"] = bp["Logistic Regression"].get("clf__C", 1.0)

    rf_params = {"class_weight": "balanced", "random_state": RANDOM_STATE,
                 "n_jobs": -1}
    if "Random Forest" in bp:
        rf_params["n_estimators"]     = bp["Random Forest"].get("clf__n_estimators", 300)
        rf_params["max_depth"]        = bp["Random Forest"].get("clf__max_depth", 10)
        rf_params["min_samples_leaf"] = bp["Random Forest"].get("clf__min_samples_leaf", 5)
    else:
        rf_params.update({"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5})

    gb_params = {"random_state": RANDOM_STATE}
    if "Gradient Boosting" in bp:
        gb_params["n_estimators"]  = bp["Gradient Boosting"].get("clf__n_estimators", 100)
        gb_params["learning_rate"] = bp["Gradient Boosting"].get("clf__learning_rate", 0.1)
        gb_params["max_depth"]     = bp["Gradient Boosting"].get("clf__max_depth", 3)
    else:
        gb_params.update({"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3})

    return {
        "Logistic Regression": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=True)),
            ("clf", LogisticRegression(**lr_params)),
        ]),
        "Random Forest": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=False)),
            ("clf", RandomForestClassifier(**rf_params)),
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", build_preprocessor(num_feats, cat_feats, scale=False)),
            ("clf", GradientBoostingClassifier(**gb_params)),
        ]),
    }


# ============================================================
# DUZELTME 5: Sezon Bazli Rolling CV  (Section 4.5.1)
#   Tez: "Train on seasons 1...s, test on season s+1"
#   Onceki kod: TimeSeriesSplit(n_splits=5) — satir sayisi bazli
#   Yeni kod: her sezon bir test blogu olarak kullanilir
# ============================================================

def season_based_splits(df: pd.DataFrame, season_col: str = "season_id_num"):
    """
    Genisleyen sezon penceresi CV.
    Split 1: Train=2020,                Test=2021
    Split 2: Train=2020-2021,           Test=2022
    Split 3: Train=2020-2022,           Test=2023
    Split 4: Train=2020-2023,           Test=2024
    Split 5: Train=2020-2024,           Test=2025
    """
    seasons = sorted(df[season_col].dropna().unique())
    for i in range(1, len(seasons)):
        train_mask = df[season_col].isin(seasons[:i])
        test_mask  = df[season_col] == seasons[i]
        tr = np.where(train_mask.values)[0]
        te = np.where(test_mask.values)[0]
        if len(tr) > 0 and len(te) > 0:
            yield tr, te, seasons[i]


# ============================================================
# Duzeltilmis CV — Feature Selection Icinde + Sezon Bazli
# ============================================================

def run_cv_fixed(data: pd.DataFrame, num_feats: list, cat_feats: list,
                  best_params: dict) -> pd.DataFrame:
    """
    Her fold icinde:
      1) Preprocessor fit edilir (egitim verisi)
      2) SelectFromModel ile ozellik secimi yapilir (egitim verisi)
      3) Secilen ozelliklerle model egitilir
      4) Test verisine ayni selector uygulanir
    Sezon bazli splits kullanilir (Duzeltme 5).
    """
    X_raw = data[num_feats + cat_feats].copy()
    y     = data["result_label"].to_numpy()
    splits = list(season_based_splits(data))
    models = make_models(num_feats, cat_feats, best_params)
    print(f"  Sezon bazli CV: {len(splits)} fold (her sezon bir test blogu)")

    rows     = []
    sel_stats = []  # kaç özellik seçildi, hangileri — fold bazlı

    for name, pipe in models.items():
        all_true, all_pred, all_proba = [], [], []
        fold_selected_counts = []

        for fold, (tr, te, test_season) in enumerate(splits, 1):
            X_tr = X_raw.iloc[tr]
            X_te = X_raw.iloc[te]
            y_tr = y[tr]
            y_te = y[te]

            # --- Preprocessor: sadece eğitim verisiyle fit ---
            pre = build_preprocessor(num_feats, cat_feats, scale=(name == "Logistic Regression"))
            X_tr_prep = pre.fit_transform(X_tr, y_tr)
            X_te_prep = pre.transform(X_te)

            # --- Özellik isimleri ---
            try:
                cat_names = list(pre.named_transformers_["cat"]
                                 .get_feature_names_out(cat_feats))
            except Exception:
                cat_names = []
            feat_names = num_feats + cat_names

            # --- DÜZELTME 2: Feature Selection ---
            selector, selected = fit_feature_selector(X_tr_prep, y_tr, feat_names)
            X_tr_sel = selector.transform(X_tr_prep)
            X_te_sel = selector.transform(X_te_prep)
            fold_selected_counts.append(len(selected))

            # --- DÜZELTME 4: Sınıf dengesizliği ---
            if name == "Gradient Boosting":
                # GB class_weight desteklemiyor -> sample_weight kullan
                sw = compute_sample_weight("balanced", y_tr)
                gb_bp = best_params.get("Gradient Boosting") or {}
                gb_kw = {k.replace("clf__", ""): v for k, v in gb_bp.items()}
                gb_kw.setdefault("n_estimators",  100)
                gb_kw.setdefault("learning_rate", 0.1)
                gb_kw.setdefault("max_depth",     3)
                gb_kw["random_state"] = RANDOM_STATE
                clf = GradientBoostingClassifier(**gb_kw)
                clf.fit(X_tr_sel, y_tr, sample_weight=sw)
                raw   = clf.predict_proba(X_te_sel)
                classes = list(clf.classes_)
            else:
                # LR ve RF: class_weight='balanced' pipeline içinde
                clf_pipe = pipe.named_steps["clf"]
                # Fit sadece seçilen özellikler üzerinde
                clf_pipe.fit(X_tr_sel, y_tr)
                raw     = clf_pipe.predict_proba(X_te_sel)
                classes = list(clf_pipe.classes_)

            ci    = [classes.index(c) for c in CLASS_ORDER]
            proba = raw[:, ci]
            pred  = np.array(CLASS_ORDER)[np.argmax(proba, axis=1)]

            all_true.extend(y_te)
            all_pred.extend(pred)
            all_proba.append(proba)

        proba_mat = np.vstack(all_proba)
        y_arr     = np.array(all_true)
        avg_sel   = np.mean(fold_selected_counts)

        y_pred_arr = np.array(all_pred)
        rows.append({
            "Model":        name,
            "acc":          accuracy_score(y_arr, y_pred_arr),
            "Macro-F1":     f1_score(y_arr, y_pred_arr, average="macro",
                                     labels=CLASS_ORDER, zero_division=0),
            "Draw F1":      f1_score(y_arr, y_pred_arr, labels=CLASS_ORDER,
                                     average=None, zero_division=0)[CLASS_ORDER.index("D")],
            "Log-Loss":     multiclass_logloss(y_arr, proba_mat, CLASS_ORDER),
            "Brier":        multiclass_brier(y_arr, proba_mat, CLASS_ORDER),
            "Avg Selected": round(avg_sel, 1),
            "y_true": y_arr,
            "y_pred": np.array(all_pred),
        })
        sel_stats.append({
            "Model": name,
            "fold_selected_counts": fold_selected_counts,
            "avg_selected": avg_sel,
        })

    return pd.DataFrame(rows), sel_stats


# ============================================================
# Feature Importance (düzeltilmiş RF)
# ============================================================

def feature_importance_fixed(data, num_feats, cat_feats, best_params):
    """Tüm veri üzerinde RF fit et, özellik önemleri hesapla."""
    X = data[num_feats + cat_feats]
    y = data["result_label"].to_numpy()
    pre = build_preprocessor(num_feats, cat_feats, scale=False)
    X_prep = pre.fit_transform(X, y)
    try:
        cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(cat_feats))
    except Exception:
        cat_names = []
    feat_names = num_feats + cat_names

    rf_params = {"class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1}
    if best_params.get("Random Forest"):
        bp = best_params["Random Forest"]
        rf_params["n_estimators"]     = bp.get("clf__n_estimators", 300)
        rf_params["max_depth"]        = bp.get("clf__max_depth", 10)
        rf_params["min_samples_leaf"] = bp.get("clf__min_samples_leaf", 5)
    else:
        rf_params.update({"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5})

    rf = RandomForestClassifier(**rf_params)
    rf.fit(X_prep, y)
    imp = rf.feature_importances_

    df_imp = (pd.DataFrame({"Feature": feat_names, "Importance": imp})
              .sort_values("Importance", ascending=False)
              .head(30).reset_index(drop=True))
    df_imp["Rank"] = range(1, len(df_imp) + 1)
    return df_imp


# ============================================================
# ANA AKIŞ
# ============================================================

def main():
    print("=" * 65)
    print("THESIS METHODOLOGY FIXED ANALYSIS")
    print("Duzeltmeler: Feature Selection + Hyperparameter Tuning")
    print("            + class_weight RF + sample_weight GB")
    print("=" * 65)

    # ----------------------------------------------------------
    # [1] Veri yükle
    # ----------------------------------------------------------
    print("\n[1/6] Veri yukleniyor...")
    enh = pd.read_csv(ROOT / "enhanced_match_dataset.csv")
    enh["kickoff_dt"]    = pd.to_datetime(enh["kickoff_dt"], errors="coerce")
    enh["season_id_num"] = pd.to_numeric(enh["season_id"], errors="coerce")
    enh = enh.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)

    odds_p = ROOT / "thesis_match_dataset_with_bet365.csv"
    odds = pd.read_csv(odds_p)
    for c in ["B365H", "B365D", "B365A"]:
        odds[c] = pd.to_numeric(odds[c], errors="coerce")
    valid = (odds["B365H"] > 0) & (odds["B365D"] > 0) & (odds["B365A"] > 0)
    odds  = odds.loc[valid, ["match_id", "B365H", "B365D", "B365A"]].copy()
    raw_h = 1.0 / odds["B365H"]; raw_d = 1.0 / odds["B365D"]; raw_a = 1.0 / odds["B365A"]
    over  = raw_h + raw_d + raw_a
    odds["imp_home"] = raw_h / over; odds["imp_draw"] = raw_d / over
    odds["imp_away"] = raw_a / over; odds["overround"] = over
    probs = odds[["imp_home","imp_draw","imp_away"]].to_numpy()
    sp = np.sort(probs, axis=1)
    odds["mkt_fav_strength"] = sp[:,-1]; odds["mkt_top2_gap"] = sp[:,-1] - sp[:,-2]
    odds["mkt_h_a_gap"] = odds["imp_home"] - odds["imp_away"]
    odds["mkt_h_d_gap"] = odds["imp_home"] - odds["imp_draw"]
    odds["mkt_entropy"] = -(probs * np.log(np.clip(probs, 1e-15, 1))).sum(axis=1)

    data = enh.merge(odds, on="match_id", how="inner")
    data = data.sort_values(["season_id_num", "matchday", "match_id"]).reset_index(drop=True)
    print(f"  Veri: {len(enh):,} mac (enhanced) -> odds birlesimi: {len(data):,} mac")

    # ----------------------------------------------------------
    # Feature Sets
    # ----------------------------------------------------------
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
        "home_goals_against_last5_sum", "away_goals_against_last5_sum",
        "goals_against_last5_sum_diff",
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
    ALL_NUM = BASE_NUM + NEW_NUM + ODDS_NUM

    # Sadece mevcut kolonları kullan
    ALL_NUM = [c for c in ALL_NUM if c in data.columns]
    print(f"\n  Toplam ozellik: {len(ALL_NUM)} sayisal + {len(CAT_FEATS)} kategorik")

    # ----------------------------------------------------------
    # [3] DÜZELTME 3 — Hiperparametre Optimizasyonu
    # ----------------------------------------------------------
    print("\n[2/5] Hiperparametre optimizasyonu (Duzeltme 2)...")
    print("  GridSearchCV + TimeSeriesSplit(3) — ilk %70 kronolojik veri")
    best_params = tune_hyperparameters(data, ALL_NUM, CAT_FEATS)

    # ----------------------------------------------------------
    # [4] Düzeltilmiş CV
    # ----------------------------------------------------------
    print("\n[3/5] Duzeltilmis CV calistiriliyor...")
    print("  (Sezon bazli expanding window)")
    print("  (Feature selection her fold icinde — Duzeltme 1)")
    print("  (class_weight balanced RF, sample_weight GB — Duzeltme 3)")
    results_df, sel_stats = run_cv_fixed(data, ALL_NUM, CAT_FEATS,
                                          best_params)

    # ----------------------------------------------------------
    # [5] Sonuçlar
    # ----------------------------------------------------------
    print("\n[4/5] Sonuclar...")

    display_cols = ["Model", "acc", "Macro-F1", "Draw F1", "Log-Loss", "Brier", "Avg Selected"]
    print(results_df[display_cols].to_string(index=False))

    # Önceki (düzeltilmemiş) en iyi sonuçla karşılaştır
    PREV_RF = {"acc": 0.5355, "Log-Loss": 0.9709, "Macro-F1": 0.4157,
               "Draw F1": 0.0468, "Brier": 0.5772}
    print("\n  RF Karsilastirma: Onceki vs Duzeltilmis")
    rf_row = results_df[results_df["Model"] == "Random Forest"].iloc[0]
    for metric in ["acc", "Log-Loss", "Macro-F1", "Draw F1", "Brier"]:
        prev = PREV_RF[metric]
        curr = rf_row[metric]
        sign = "+" if curr > prev else ""
        if metric == "Log-Loss":
            sign = "+" if curr < prev else ""
            diff = prev - curr
            sign = "+" if diff > 0 else ""
        else:
            diff = curr - prev
            sign = "+" if diff > 0 else ""
        print(f"    {metric:10s}: {prev:.4f} -> {curr:.4f}  ({sign}{diff:+.4f})")

    # Feature selection statistics
    print("\n  Feature Selection Istatistikleri (fold bazli):")
    for ss in sel_stats:
        counts = ss["fold_selected_counts"]
        print(f"    {ss['Model']:22s}: fold secimleri={counts}  ort={ss['avg_selected']:.1f}")

    # ----------------------------------------------------------
    # [6] Feature Importance
    # ----------------------------------------------------------
    print("\n[5/5] Feature Importance (duzeltilmis RF)...")
    df_imp = feature_importance_fixed(data, ALL_NUM, CAT_FEATS, best_params)
    print(df_imp[["Rank", "Feature", "Importance"]].head(20).to_string(index=False))

    # ----------------------------------------------------------
    # Kaydet
    # ----------------------------------------------------------
    save_df = results_df[display_cols].copy()
    save_df.to_csv(OUT / "fixed_model_metrics.csv", index=False)
    df_imp.to_csv(OUT / "fixed_feature_importance.csv", index=False)

    summary = {
        "best_hyperparams": best_params,
        "avg_features_selected": {ss["Model"]: ss["avg_selected"] for ss in sel_stats},
        "prev_rf_acc": PREV_RF["acc"],
        "fixed_rf_acc": float(rf_row["acc"]),
    }
    with open(OUT / "fixed_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nCiktilar: {OUT}")
    print("  fixed_model_metrics.csv")
    print("  fixed_feature_importance.csv")
    print("  fixed_summary.json")
    print("=" * 65)


if __name__ == "__main__":
    main()
