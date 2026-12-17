"""Hierarchical Bayesian Shot Probability & Uncertainty Modeling (bayesian_shot.py).

This module implements a Bayesian logistic regression framework using PyMC and ArviZ
to estimate field-goal make probabilities, Expected Points Per Shot (xPPS), and
epistemic uncertainty across unsupervised tactical player archetypes (K-Means clusters).

Core Methodology:
    - Beyond the "Average Player": Replaces single league-wide baselines (complete
      pooling) with hierarchical partial pooling, estimating archetype-specific
      intercepts and feature slopes shrunk toward league-level hyper-priors.
    - Non-Centered Parameterization: Improves NUTS MCMC sampling geometry and prevents
      divergences across small-sample player clusters.
    - Value Decomposition: Separates pure spatial/context Shot Quality (xPPS_avg) from
      tactical Role Effect (xPPS_prof - xPPS_avg) and execution residuals (Shot Making).
    - Honest Uncertainty: Provides full posterior predictive distributions (IQR and 94%
      HDI) alongside point estimates, achieving near-commercial discriminative accuracy
      (ROC-AUC 0.710 vs. 0.719 benchmark) with superior league calibration.

Key Functions:
    - fit(): Trains complete-pooling or partial-pooling Bayesian models via NUTS.
    - evaluate_features_bayesian(): Ranks feature relevance using Probability of
      Direction (pd), 94% HDI, and cross-archetype slope dispersion (sigma_betas).
    - evaluate_global_uncertainty(): Quantifies shot-level and group-level IQR and 94% HDI.
    - analyze_xpps_and_shot_making(): Computes volume-weighted xPPS metrics and plots
      the decomposition between Shot Quality, Role Effect, and real efficiency.
    - plot_pooling_impact(): Visualizes percentage-point shifts and archetype calibration.
    - plot_calibration_curve(): Plots quantile-binned reliability curves and Brier Scores.
    - reliability_diagram(): Runs Global Posterior Predictive Checks (PPC) against actuals.
"""

import pymc as pm
import arviz as az
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import sys
from sklearn.preprocessing import StandardScaler
import joblib
import argparse

from paths import MATCHES, ALIASES, MODELS, RESULTS
from groups import CLUSTER_NAMES

from data_loader.skillcorner import load_events, load_game, match_dir
import plots_bayesian_shot_quality as bsq

from features.kin import Kinematics
from features.time_voronoi import shot_voronoi_features
from features.kin import player_typical_speeds
SPEEDS = None  # typical speed of each player, filled when the shots are rebuilt
# Leftovers from earlier versions: their features are still stored in the shot table, but the model does not use them
from features.graph_metrics import GraphMetrics
from features.pos import Position
from features.players import Players


results_path = RESULTS  # figures

def describe(agg):
    g = agg.groupby("cluster").agg(players=("player_id", "size"), attempts=("attempts", "sum"), mades=("mades", "sum"),
                                   three=("three", "sum"), rim=("rim", "sum"), games=("games", "sum"))
    return pd.DataFrame({"players": g["players"], "shots_per_game": g["attempts"] / g["games"],
                         "fg": g["mades"] / g["attempts"], "three_share": g["three"] / g["attempts"],
                         "rim_share": g["rim"] / g["attempts"]})

def extreure_vectors_tir(game, shot, events=None) -> dict:
    """Call each features class independently and sum the subvectors"""
    # Call each class independently
    feat_kin = Kinematics(game, shot).get_features()
    feat_vor = shot_voronoi_features(game, shot, SPEEDS)
    feat_graph = GraphMetrics(game, shot).get_features()
    feat_pos = Position(game, shot, events=events).get_features()
    feat_players = Players(shot, events=events).get_features()

    # Shooting context metrics
    feat_base = {
        "shot_distance": round(float(shot.get("distance", 15.0)), 2),
        "closest_def_dist": round(float(feat_graph.get("min_dist_to_shot_line", 4.0)), 2),
        "is_three": int(bool(shot.get("three", False))),
        "shot_clock": float(shot.get("shotClock", 12.0)),
    }

    # Full vector of features
    vector_total = {**feat_base, **feat_kin, **feat_vor, **feat_graph, **feat_pos, **feat_players,}

    return {
        "base": feat_base,
        "kinematics": feat_kin,
        "voronoi": feat_vor,
        "graph": feat_graph,
        "position": feat_pos,
        "players": feat_players,
        "vector_total": vector_total,
    }

# Path to the file with SkillCorner data matches
root_dir = MATCHES

########################################################
############# LOAD SHOTS DATA FROM GAMES ###############
########################################################
# Path of the file where all features data for all shots are stored
SHOTS_FILE = MODELS / 'all_shots_data.pkl'

# Run switches, set from the command line (see main.py): python bayesian_shot.py [--rebuild-shots] [--refit]
parser = argparse.ArgumentParser(description='Hierarchical Bayesian shot model')
parser.add_argument('--rebuild-shots', action='store_true', help='recompute the shot features from data/matches')
parser.add_argument('--refit', action='store_true', help='sample the Bayesian models again instead of loading them')
args = parser.parse_args()

load_from_file = not args.rebuild_shots # True if all game data is already stored in a file
if load_from_file:
    shots_df = pd.read_pickle(SHOTS_FILE)
else:
    game_ids = sorted(int(f.name) for f in root_dir.iterdir() if f.is_dir())  # every game in data/matches

    # Extract all available parameter names
    folder = match_dir(root_dir, game_ids[0])
    game = load_game(folder)
    events = load_events(folder)
    shot = events.shots.iloc[0]
    raw_parameters = list(events.shots.columns)
    vectors = extreure_vectors_tir(game, shot, events)
    vectors_parameters = list(vectors['vector_total'].keys())

    # Create list where the dataframes of each game will be stored
    all_games_shots = []
    SPEEDS = player_typical_speeds([load_game(match_dir(root_dir, g)) for g in game_ids])
    for game_id in game_ids:
        print("Loading game_id ", game_id, "data")
        # Load game data
        folder = match_dir(root_dir, game_id)
        game = load_game(folder)
        events = load_events(folder)
        shot = events.shots.iloc[0]

        if events.shots.empty:
            print(f"No shots in game {game_id}. Skipping.")
            continue

        # Extract additional parameters of each shot
        # Each shot with its own data (it used `shot`, the first shot of the game, for all of them);
        # shots without 5v5 tracking at the release get NaN features
        vectors_list = []
        for shot_data in events.shots.to_dict('records'):
            try:
                vectors_list.append(extreure_vectors_tir(game, shot_data, events)['vector_total'])
            except ValueError:
                vectors_list.append({})

        # Create dataframe for shot additional parameters
        vectors_df = pd.DataFrame(vectors_list, columns=vectors_parameters, index=events.shots.index)

        # Merge all game data in a single dataframe
        game_shots_df = pd.concat([events.shots, vectors_df], axis=1)

        # Store dataframe in the global list
        all_games_shots.append(game_shots_df)

        # Print info
        print("Current game processed shots:", len(game_shots_df))

    # Merge all games data in a single dataframe
    shots_df = pd.concat(all_games_shots, axis=0, ignore_index=True)

    ### Additional variables
    bsq.add_model_columns(shots_df)

    # Store dataframe to pickle
    shots_df.to_pickle(SHOTS_FILE)
    print("Pickle file stored")


print(f"Total number of processed shots: {shots_df.shape[0]}")

print("Number of layups:", shots_df['is_layup'].sum())
print("Shot types: ", shots_df['shotType'].value_counts())

print("List of available shot information:")
print(list(shots_df.columns))

########################################################
########### LOAD PLAYER CLUSTER ALLOCATION #############
########################################################
# Read file with player aggregate data, including cluster number
agg = pd.read_csv(MODELS / "player_aggregates_clustered.csv")
agg["player_id"] = agg["player_id"].astype(int)

# Map shooterId for the canonical player Id if player appears in duplicates
df_mapping = pd.read_csv(ALIASES)
shots_df['shooterId'] = shots_df['shooterId'].map(df_mapping.set_index('player_id')['canonical_player_id']).fillna(shots_df['shooterId'])

# Add a column to shots_df with the cluster of each shooter (NaN if not in the season aggregates)
shots_df["profile"] = shots_df["shooterId"].astype(int).map(agg.set_index("player_id")["cluster"])

########################################################
############# PREPARE DATA FOR THE MODEL ###############
########################################################

### Choosing variables for the model
# position (log_distance and product of distance and time to defender (def_time_x_dist)), defensive pressure (def_time_to_shooter, shooter_voronoi_area), spacing
# (corridor_time_margin, paint_time_margin), kinetics (shooter_speed, closest_def_speed), release time and angles
FEATURES = ['log_distance', 'def_time_to_shooter', 'corridor_time_margin', 'paint_time_margin',
                         'shooter_voronoi_area', 'shot_angle_baseline', 'closest_def_angle', 'ball_angle_xy',
                         'ball_angle_z', 'def_time_x_dist', 'releaseTime', 'shooter_speed', 'closest_def_speed']

# Group all useful data in a single dataframe
model_data_df = shots_df[FEATURES + ['profile'] + ['outcome']]


# Print how many NaN variables are there in each column
nans_per_col = model_data_df.isna().sum()
print("Variables with NaNs:\n", nans_per_col[nans_per_col > 0])

# Remove NaN variables
model_data_clean_df = model_data_df.dropna()
mask_na = model_data_df.notna().all(axis=1) # Boolean list showing which rows have any nan
print('Number of original shots:', model_data_df.shape[0])
print("Number of shots after NaN filtering:", model_data_clean_df.shape[0])

# Scale data with continuous values
model_data_feat_df = model_data_clean_df[FEATURES]
scaler = StandardScaler()
model_data_feat_df_scaled = scaler.fit_transform(model_data_feat_df)
joblib.dump(scaler, MODELS / 'features_scaler.pkl') # store scaler to be used if in the future other unseen features need to be evaluated with the model
# data_original = scaler.inverse_transform(X_scaled) # how to recover original data

# Extract shot outcomes (Scored/Missed)
model_data_outcome_df = model_data_clean_df['outcome'].astype(int) # in binary format: True->1 / False->0
y = model_data_outcome_df.to_numpy()

# Extract cluster groups
model_data_group_df = model_data_clean_df['profile'].astype(int)
group = model_data_group_df.to_numpy()

# Define shot feaure matrix, used to run the model
X_matrix = model_data_feat_df_scaled.astype(float)

# Check to the colinearity of the used variables. Using variables too correlated is not recommended
bsq.check_colinearity(model_data_clean_df, POI = FEATURES, plot_matrix=True)

########################################################
############## BAYESIAN INFERENCE MODEL ################
########################################################

def fit(X, y, group=None, n_groups=0, group_names=None):
  """Fit a Bayesian logistic regression model for shot make probability.

      Supports two pooling modes:
      - Complete pooling (group=None): estimates a single league-wide baseline.
      - Hierarchical partial pooling (group provided): estimates cluster-specific
        intercepts and slopes using non-centered parameterization.
  """
  # Define coordinates element for ArviZ InferenceData dimensions
  coords = {"features": FEATURES}

  if group is not None:
    if group_names is None:
      group_names = [f"Cluster_{i}" for i in range(n_groups)]
    coords["groups"] = group_names
    group_idx = np.asarray(group, dtype="int32")

  with pm.Model(coords=coords):
    # Define league hyper-priors. Mean behavior of the league for all players
    mu_alpha = pm.Normal("intercept", 0.0, 1.0)
    mu_betas = pm.Normal("betas", 0.0, 1.0, dims="features")

    ## Compute linear predictor for shot outcome probability
    if group is None:
      ## Complete pooling: shared incercept and slopes across all shots (average players)
      eta = mu_alpha + pm.math.dot(X, mu_betas)
    else:
      ## Hierarchical partial pooling: cluster-specific intercepts and slopes

      # Group intercepts
      sigma_alpha = pm.HalfNormal("sigma_intercept", 0.5)
      z_alpha = pm.Normal("z_intercept", 0.0, 1.0, dims="groups")
      alpha_group = pm.Deterministic("alpha_group", mu_alpha + sigma_alpha * z_alpha, dims="groups") # computed from the league hyper-prior and the group-specific random effect

      # Group slope (shape: n_groups x n_features)
      sigma_betas = pm.HalfNormal("sigma_betas", 0.5, dims="features")
      z_betas = pm.Normal("z_betas", 0.0, 1.0, dims=("groups", "features"))
      betas_group = pm.Deterministic("betas_group", mu_betas + sigma_betas * z_betas, dims=("groups", "features")) # computed from the league hyper-prior and the group-specific random effect

      # Linear predictor (log-odds) indexed by each shooter's cluster
      eta = alpha_group[group_idx] + pm.math.sum(X * betas_group[group_idx], axis=1)

    # Bernoulli likelihood mapping log-odds (eta) to binary shot outcomes via sigmoid link
    pm.Bernoulli("y", logit_p=eta, observed=y)

    # Run MCMC sampling (NUTS)
    trace =  pm.sample(1000, tune=1000, chains=4, target_accept=0.95,
        quiet=True, progressbar=False, idata_kwargs={"log_likelihood": True}, random_seed=42,)

    # Generate posterior predictive samples for model calibration and validation checks
    pm.sample_posterior_predictive(trace, extend_inferencedata=True, progressbar=False, random_seed=42,)

    return trace

## Load group labels
names = [int(c) for c in sorted(shots_df["profile"].dropna().unique())]
labels = [CLUSTER_NAMES.get(c, f"Profile {c}") for c in names]

##### Run the Bayesian inference model
fit_bayesian = args.refit # False if Bayesian inference data is already stored in a file (run only diagnosis)
if fit_bayesian:
    # Run model for the average player
    average = fit(X_matrix, y)
    print("Fitted average player model")
    average.to_netcdf(MODELS / "bayesian_shot_average.nc")
    print("Saved average player model")

    # Run model for cluster-informed data
    profile = fit(X_matrix, y, group, len(labels))
    print("Fitted profile model")
    profile.to_netcdf(MODELS / "bayesian_shot_kmeans.nc")
    print("Saved profile model")
else:
    average = az.from_netcdf(MODELS / "bayesian_shot_average.nc")
    print("Loaded average player model")
    profile = az.from_netcdf(MODELS / "bayesian_shot_kmeans.nc")
    print("Loaded profile model")

    print("Available variables for average: ", list(average.posterior.data_vars))
    print("Available variables for profile: ", list(profile.posterior.data_vars))


########################################################
############### RESULTS AND DIAGNOSTICS ################
########################################################
# Allow pandas to show all columns and parameters
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)

# Posterior summaries: means, HDI 94% and r-hat
print("=== BASE MODEL (COMPLETE POOLING - NO GROUPS) ===")
print("Divergencies:", int(average.sample_stats["diverging"].sum()))
print(az.summary(average, var_names=["intercept", "betas"], hdi_prob=0.94))

print("\n=== HIERARCHICAL MODEL (PARTIAL POOLING - HYPERPARAMETERS AND SIGMAS) ===")
print("Divergencies:", int(profile.sample_stats["diverging"].sum()))
print(az.summary(profile,
        var_names=["intercept", "betas", "sigma_intercept", "sigma_betas"], hdi_prob=0.94,))

print("\n=== HIERARCHICAL MODEL (PARTIAL POOLING - INTERCEPTS AND SLOPES PER GROUP) ===")
print(
    az.summary(profile, var_names=["alpha_group", "betas_group"], hdi_prob=0.94))

# Table (rows = features, columns = groups) with the posterior mean of each slope
betas_summary = (profile.posterior["betas_group"].mean(dim=["chain", "draw"]).to_pandas().T)

print("\n=== TABLE COMPARING SLOPES (MEAN GROUP POSTERIOR) ===")
print(betas_summary.round(3))

print("\n=== TABLE COMPARING COMPONENTS ===")
df_feat_eval = bsq.evaluate_features_bayesian(profile, FEATURES)
print(df_feat_eval.round(3).to_string())

########### Additional diagnostic plots
## Corner Plot (Pair Plot)
# bsq.plot_corner(trace, var_names = ['intercept', 'betas'])

## Pooling impact: bar plot comparing predicted shot making rates vs. actual shot making rates
bsq.plot_pooling_impact(average, profile, FEATURES, group, X_matrix, labels, y)

## Forest plot
# positive values -> increasing this variable increases the shot success probaiblity
# negative values -> increasing this variable decreases the shot success probability
# Since the variables are standarized, they are directly comparable (only continuous variables, not discrete): a variable at +0.50 has a doubled effect than a variable at +0.25
bsq.plot_forest(average, profile, var_names=["betas"]) # for the average
bsq.plot_forest_group(profile, average, var_names=["betas_group"]) # per group

## Reliability diagram: compare average and profile distributions
bsq.reliability_diagram(average, profile, y)

## Calibration curve: predicted shot probability vs actual shot outcome. Best line is the one what follows the 1:1 relation
sqe = bsq.plot_calibration_curve(average, profile, X_matrix, y, group, n_bins=8, results_path=results_path)

## Compare our shotQuality value with the value from SkillCorner
bsq.compare_shotQuality(average, profile, X_matrix, group, model_data_outcome_df, shots_df['shotQuality'][mask_na],
                          three=shots_df['is_three'][mask_na])

# Compute expected points-per-shot (xPPS) and compare shot making
bsq.analyze_xpps_and_shot_making(average, profile, X_matrix, shots_df[mask_na])

# Evaluate the uncertainty of the inferred probabilities
bsq.evaluate_global_uncertainty(average, profile, shots_df[mask_na], X_matrix)
