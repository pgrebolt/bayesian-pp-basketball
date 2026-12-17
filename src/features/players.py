"""Player profiling and player-specific quality metrics for basketball shot analysis.

=============================================================================
MATHEMATICAL FORMULAS FOR PLAYER METRICS
=============================================================================
1. Empirical Bayes Smoothed Shot-Type Grade (0 - 100):
   Shrinks low sample sizes towards league average baseline:
   Grade_{p, type} = 100 * (m * p_league_type + k_{p, type}) / (m + n_{p, type})
   where m = 5.0 (prior sample weight),
         p_league_type = league average FG% for that shot type,
         n_{p, type} = player's attempts of that type,
         k_{p, type} = player's makes of that type.

2. Overall Bayesian Shooting Grade (0 - 100):
   Grade_{p, overall} = 100 * (m * p_league_overall + total_makes_p) / (m + total_att_p)

3. Skill Delta over Expected (percentage points):
   grade_vs_league_delta = Grade_{p, type} - 100 * p_league_type
   (Positive means player converts this shot type substantially above league average)

4. In-Game Sequential Rhythm & Momentum (computed strictly prior to frame t):
   game_shots_prior = count_{i < t}(shot_i in current game)
   game_makes_prior = count_{i < t}(make_i in current game)
   game_fg_pct_prior = game_makes_prior / game_shots_prior if game_shots_prior > 0 else 0.0

5. In-Game Hot-Hand / Cold Streak (consecutive identical outcomes entering shot):
   current_streak_prior = +S if last S shots in game were makes
                          -S if last S shots in game were misses
                           0 if first shot of game
=============================================================================
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_score

# League prior sample size for Empirical Bayes shrinkage
PRIOR_SAMPLE_SIZE = 5.0


def categorize_shot_type(row: pd.Series) -> str:
    """Classify a shot into one of six canonical categories."""
    if row.get("is_layup_or_dunk", 0) == 1:
        return "layup_or_dunk"
    if row.get("is_floater", 0) == 1:
        return "floater"
    if row.get("is_three", 0) == 1:
        if row.get("is_catch_and_shoot", 0) == 1:
            return "catch_and_shoot_three"
        return "pullup_three"
    if row.get("is_catch_and_shoot", 0) == 1:
        return "catch_and_shoot_midrange"
    return "pullup_midrange"


class PlayerProfiler:
    """Computes player profiling, shot-type Bayesian grades, and in-game rhythm."""

    def __init__(self, prior_m: float = PRIOR_SAMPLE_SIZE, aggregates_csv: Optional[str] = None):
        self.prior_m = float(prior_m)
        self.aggregates_csv = aggregates_csv or "opendata-basketball/data/aggregates/acb_shotsaggregates_20252026.csv"
        self.league_baselines: Dict[str, float] = {}
        self.overall_league_baseline: float = 0.45
        self.player_profiles: Dict[int, dict] = {}

    def fit(self, df: pd.DataFrame):
        """Fit empirical Bayesian baselines using season aggregates or tracking shots."""
        df = df.copy()
        if "shot_category" not in df.columns:
            df["shot_category"] = df.apply(categorize_shot_type, axis=1)

        # Baseline category averages from tracking shots
        cat_stats = df.groupby("shot_category")["outcome"].agg(["count", "mean"])
        self.league_baselines = cat_stats["mean"].to_dict()
        self.overall_league_baseline = float(df["outcome"].mean())

        # Check if full season aggregates are available (SkillCorner official season data)
        agg_path = Path(self.aggregates_csv)
        if agg_path.exists():
            agg_df = pd.read_csv(agg_path)
            profiles = {}
            # Map canonical category to aggregates columns (attempts, mades)
            cat_map = {
                "floater": ("cst_floater_attempts", "cst_floater_mades"),
                "layup_or_dunk": ("rim_attempts", "rim_mades"),
                "catch_and_shoot_three": ("cns_three_attempts", "cns_three_mades"),
                "pullup_three": ("od_three_attempts", "od_three_mades"),
                "catch_and_shoot_midrange": ("cns_two_attempts", "cns_two_mades"),
                "pullup_midrange": ("od_two_attempts", "od_two_mades"),
            }

            for _, prow in agg_df.iterrows():
                pid = int(prow["player_id"])
                tot_att = float(prow.get("attempts", 0))
                tot_mades = float(prow.get("mades", 0))
                ov_grade = 100.0 * (self.prior_m * self.overall_league_baseline + tot_mades) / (self.prior_m + tot_att) if (self.prior_m + tot_att) > 0 else 45.0

                cat_grades = {}
                for cat, (att_col, made_col) in cat_map.items():
                    c_att = float(prow.get(att_col, 0)) if pd.notnull(prow.get(att_col)) else 0.0
                    c_mades = float(prow.get(made_col, 0)) if pd.notnull(prow.get(made_col)) else 0.0
                    l_base = self.league_baselines.get(cat, 0.40)
                    c_grade = 100.0 * (self.prior_m * l_base + c_mades) / (self.prior_m + c_att)
                    cat_grades[cat] = {
                        "attempts": int(c_att),
                        "makes": int(c_mades),
                        "raw_fg_pct": round(100.0 * c_mades / c_att, 1) if c_att > 0 else np.nan,
                        "bayes_grade": round(c_grade, 2),
                    }

                profiles[pid] = {
                    "player_name": prow.get("player_name", ""),
                    "team_name": prow.get("team_name", ""),
                    "total_attempts": int(tot_att),
                    "total_makes": int(tot_mades),
                    "overall_grade": round(ov_grade, 2),
                    "categories": cat_grades,
                }
            self.player_profiles = profiles
        else:
            # Fallback: compute empirical Bayes grades from tracking shots
            profiles = {}
            for pid, pgroup in df.groupby("shooterId"):
                tot_att = len(pgroup)
                tot_makes = int(pgroup["outcome"].sum())
                overall_grade = 100.0 * (self.prior_m * self.overall_league_baseline + tot_makes) / (self.prior_m + tot_att)

                cat_grades = {}
                for cat, l_base in self.league_baselines.items():
                    cat_group = pgroup[pgroup["shot_category"] == cat]
                    cat_att = len(cat_group)
                    cat_makes = int(cat_group["outcome"].sum())
                    cat_grade = 100.0 * (self.prior_m * l_base + cat_makes) / (self.prior_m + cat_att)
                    cat_grades[cat] = {
                        "attempts": cat_att,
                        "makes": cat_makes,
                        "raw_fg_pct": round(100.0 * cat_makes / cat_att, 1) if cat_att > 0 else np.nan,
                        "bayes_grade": round(cat_grade, 2),
                    }

                profiles[pid] = {
                    "total_attempts": tot_att,
                    "total_makes": tot_makes,
                    "overall_grade": round(overall_grade, 2),
                    "categories": cat_grades,
                }
            self.player_profiles = profiles

        return self


    def add_player_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Bayesian player marks and in-game sequential rhythm to shots dataset."""
        df = df.copy()
        if "shot_category" not in df.columns:
            df["shot_category"] = df.apply(categorize_shot_type, axis=1)

        # Sort chronologically by game and shot frame to prevent temporal leakage
        if "startFrame" in df.columns:
            order_col = "startFrame"
        elif "period" in df.columns:
            order_col = "period"
        else:
            order_col = df.index

        df = df.sort_values(["game_id", order_col]).reset_index(drop=True)

        shooter_type_grade = []
        shooter_overall_grade = []
        grade_vs_league_delta = []
        game_shots_prior = []
        game_makes_prior = []
        game_fg_pct_prior = []
        current_streak_prior = []
        type_shots_prior = []
        type_makes_prior = []

        # Track sequential state per game
        current_game = None
        game_history = {}  # pid -> list of outcomes (bool)
        game_type_history = {}  # (pid, category) -> list of outcomes (bool)

        for _, row in df.iterrows():
            gid = row["game_id"]
            pid = row["shooter_id"]
            cat = row["shot_category"]

            # Reset history on new match
            if gid != current_game:
                current_game = gid
                game_history = {}
                game_type_history = {}

            # 1. Bayesian Player Marks
            prof = self.player_profiles.get(pid)
            if prof is not None:
                ov_gr = prof["overall_grade"]
                t_gr = prof["categories"].get(cat, {}).get("bayes_grade", self.league_baselines.get(cat, 0.45) * 100.0)
            else:
                ov_gr = self.overall_league_baseline * 100.0
                t_gr = self.league_baselines.get(cat, 0.45) * 100.0

            l_base_grade = self.league_baselines.get(cat, 0.45) * 100.0
            delta_grade = t_gr - l_base_grade

            shooter_overall_grade.append(ov_gr)
            shooter_type_grade.append(t_gr)
            grade_vs_league_delta.append(round(delta_grade, 2))

            # 2. Sequential In-Game Rhythm (strictly prior to this shot)
            p_hist = game_history.get(pid, [])
            pt_hist = game_type_history.get((pid, cat), [])

            n_p = len(p_hist)
            m_p = sum(p_hist)
            fg_p = round(m_p / n_p, 3) if n_p > 0 else 0.0

            # Compute current streak (+ makes, - misses)
            streak = 0
            if n_p > 0:
                last_outcome = p_hist[-1]
                for val in reversed(p_hist):
                    if val == last_outcome:
                        streak += 1 if last_outcome else -1
                    else:
                        break

            game_shots_prior.append(n_p)
            game_makes_prior.append(m_p)
            game_fg_pct_prior.append(fg_p)
            current_streak_prior.append(streak)
            type_shots_prior.append(len(pt_hist))
            type_makes_prior.append(sum(pt_hist))

            # Update history with current shot outcome
            outcome_val = bool(row["outcome"])
            if pid not in game_history:
                game_history[pid] = []
            game_history[pid].append(outcome_val)

            pair_key = (pid, cat)
            if pair_key not in game_type_history:
                game_type_history[pair_key] = []
            game_type_history[pair_key].append(outcome_val)

        df["shooter_overall_grade"] = shooter_overall_grade
        df["shooter_type_grade"] = shooter_type_grade
        df["grade_vs_league_delta"] = grade_vs_league_delta
        df["game_shots_prior"] = game_shots_prior
        df["game_makes_prior"] = game_makes_prior
        df["game_fg_pct_prior"] = game_fg_pct_prior
        df["current_streak_prior"] = current_streak_prior
        df["type_shots_prior"] = type_shots_prior
        df["type_makes_prior"] = type_makes_prior

        return df


def extract_player_features(shooter_id: int, shot_category: str, profiler: Optional[PlayerProfiler] = None) -> dict:
    """Convenience function to extract player marks for a single shot."""
    if profiler is None:
        return {"shooter_overall_grade": 45.0, "shooter_type_grade": 45.0, "grade_vs_league_delta": 0.0}
    prof = profiler.player_profiles.get(int(shooter_id))
    l_base = profiler.league_baselines.get(shot_category, 0.40) * 100.0
    if prof is not None:
        ov = prof["overall_grade"]
        t_gr = prof["categories"].get(shot_category, {}).get("bayes_grade", l_base)
    else:
        ov = profiler.overall_league_baseline * 100.0
        t_gr = l_base
    return {
        "shooter_overall_grade": ov,
        "shooter_type_grade": t_gr,
        "grade_vs_league_delta": round(t_gr - l_base, 2),
    }


def evaluate_player_metrics_impact(csv_path: str = "joan/shots_dataset.csv"):
    """Evaluate performance gains when adding player profiles & rhythm to graph features."""
    import shap
    import xgboost as xgb
    df = pd.read_csv(csv_path)
    profiler = PlayerProfiler(prior_m=5.0)
    profiler.fit(df)
    df_aug = profiler.add_player_features(df)

    # Save augmented dataset
    out_aug = "joan/shots_dataset_with_players.csv"
    df_aug.to_csv(out_aug, index=False)
    print(f"Saved augmented dataset with player metrics to {out_aug}")

    # Inspect Marcelinho Huertas (ID 59122)
    print("\n" + "=" * 65)
    print("PLAYER PROFILE SPOTLIGHT: Marcelinho Huertas (ID 59122)")
    print("=" * 65)
    h_prof = profiler.player_profiles.get(59122)
    if h_prof:
        print(f"Total Shots: {h_prof['total_attempts']} | Makes: {h_prof['total_makes']}")
        print(f"Overall Bayesian Grade: {h_prof['overall_grade']} (League Baseline: {profiler.overall_league_baseline*100:.1f})")
        for cat, data in h_prof["categories"].items():
            if data["attempts"] > 0:
                l_base = profiler.league_baselines.get(cat, 0.45) * 100
                print(f"  - {cat:<24}: {data['makes']}/{data['attempts']} made ({data['raw_fg_pct']}%) -> Grade: {data['bayes_grade']} (League: {l_base:.1f}%)")

    # Features comparison
    valid = df_aug["shot_quality_sc"].notnull()
    df_clean = df_aug[valid].copy()
    groups = df_clean["game_id"]

    graph_kin_features = [
        "is_three", "shot_distance", "shot_clock", "closest_def_dist",
        "is_layup_or_dunk", "is_floater", "is_catch_and_shoot", "is_pullup",
        "shooter_speed", "shooter_accel", "shooter_jerk", "shooter_v_towards_rim",
        "closest_def_speed", "closest_def_accel", "closest_def_closing_speed",
        "shooter_voronoi_area", "shooter_def_neighbors", "paint_offense_ratio",
        "better_pass_available", "pass_space_advantage", "drive_lane_clearance", "is_drive_open",
        "def_shell_connectivity", "def_pressure_centrality", "min_dist_to_shot_line",
        "shot_line_blockers", "shot_visual_blockage", "def_mismatch_total_cost",
        "offensive_spacing", "best_alternative_openness", "off_rebound_inside_count"
    ]

    player_features = [
        "shooter_overall_grade", "shooter_type_grade", "grade_vs_league_delta",
        "game_shots_prior", "game_makes_prior", "game_fg_pct_prior",
        "current_streak_prior", "type_shots_prior", "type_makes_prior"
    ]

    combined_features = graph_kin_features + player_features

    X_base = df_clean[graph_kin_features].fillna(df_clean[graph_kin_features].median())
    X_comb = df_clean[combined_features].fillna(df_clean[combined_features].median())
    y_reg = df_clean["shot_quality_sc"]
    y_cls = df_clean["outcome"]

    gkf = GroupKFold(n_splits=5)
    model_reg = xgb.XGBRegressor(
        n_estimators=90, max_depth=3, learning_rate=0.05,
        reg_lambda=8.0, reg_alpha=2.0, subsample=0.8, colsample_bytree=0.8, random_state=42
    )

    model_cls = xgb.XGBClassifier(
        n_estimators=90, max_depth=3, learning_rate=0.05,
        reg_lambda=8.0, reg_alpha=2.0, subsample=0.8, colsample_bytree=0.8, random_state=42
    )

    # 1. Shot Quality Regression Benchmark
    r2_base = cross_val_score(model_reg, X_base, y_reg, cv=gkf, groups=groups, scoring="r2").mean()
    r2_comb = cross_val_score(model_reg, X_comb, y_reg, cv=gkf, groups=groups, scoring="r2").mean()

    # 2. Shot Outcome Binary Classification Benchmark
    auc_base = cross_val_score(model_cls, X_base, y_cls, cv=gkf, groups=groups, scoring="roc_auc").mean()
    auc_comb = cross_val_score(model_cls, X_comb, y_cls, cv=gkf, groups=groups, scoring="roc_auc").mean()

    print("\n" + "=" * 65)
    print("5-FOLD GROUPKFOLD BENCHMARK: Adding Player Profiles & Rhythm")
    print("=" * 65)
    print(f"Shot Quality (xQ) R²     : Baseline = {r2_base:.4f} -> With Players = {r2_comb:.4f} (Δ = {r2_comb - r2_base:+.4f})")
    print(f"Shot Outcome (Made) AUC  : Baseline = {auc_base:.4f} -> With Players = {auc_comb:.4f} (Δ = {auc_comb - auc_base:+.4f})")

    # Fit and compute SHAP weights on combined model
    model_cls.fit(X_comb, y_cls)
    explainer = shap.TreeExplainer(model_cls)
    shap_vals = explainer(X_comb)
    mean_abs_shap = np.abs(shap_vals.values).mean(axis=0)
    shap_df = pd.Series(mean_abs_shap, index=combined_features).sort_values(ascending=False)

    print("\n" + "=" * 65)
    print("TOP 15 FEATURE WEIGHTS (Mean |SHAP| for Shot Outcome):")
    print("=" * 65)
    for rank, (feat, val) in enumerate(shap_df.head(15).items(), 1):
        tag = "[PLAYER]" if feat in player_features else "[GRAPH/KIN]"
        print(f"  {rank:>2}. {tag:<12} {feat:<28}: {val:.4f}")

    return df_aug, profiler, shap_df


class Players:
    """Historical player quality and Bayesian grades per shot type."""

    def __init__(
        self,
        arg1: Any = None,
        arg2: Any = "other",
        profiler: Optional[PlayerProfiler] = None,
        events: Any = None,
    ):
        # Support Players(game, shot, events=events) or Players(shot, events)
        shot = None
        sid = -1
        shot_type = "other"

        if isinstance(arg1, pd.Series):
            shot = arg1
            if events is None and arg2 is not None and hasattr(arg2, "shots"):
                events = arg2
        elif isinstance(arg2, pd.Series):
            shot = arg2

        if shot is not None:
            sid = shot.get("shooterId", -1)
            shot_type = categorize_shot_type(shot)
            if profiler is None and events is not None and hasattr(events, "shots"):
                profiler = PlayerProfiler().fit(events.shots)
        else:
            sid = arg1
            shot_type = str(arg2)

        try:
            sid_int = int(sid)
        except (ValueError, TypeError):
            sid_int = -1

        if profiler is not None and sid_int in profiler.player_profiles:
            prof = profiler.player_profiles[sid_int]
            self.overall_grade = prof["overall_grade"]
            self.type_grade = prof["categories"].get(shot_type, {}).get("bayes_grade", 40.0)
        else:
            self.overall_grade = 45.0
            self.type_grade = 40.0

    def get_features(self) -> dict:
        """Return the subvector of player grades for the model."""
        return {
            "shooter_overall_grade": round(float(self.overall_grade), 2),
            "shooter_type_grade": round(float(self.type_grade), 2),
        }


# Short alias
Player = Players


if __name__ == "__main__":
    evaluate_player_metrics_impact()

