"""Unsupervised Tactical Player Archetype Discovery (aggregates_analysis.py).

This module aggregates player-level shooting tendencies and spatial tracking metrics
to discover distinct tactical shooter archetypes via K-Means clustering. The resulting
cluster assignments serve as the grouping structure for the downstream hierarchical
Bayesian shot probability model (bayesian_shot.py).

Core Methodology:
    - Player-Level Feature Aggregation: Summarizes individual shot selection profiles
      (e.g., shot distance, three-point attempt rate, rim frequency, defender proximity,
      and off-the-dribble vs. catch-and-shoot tendencies) into standardized player vectors.
    - Unsupervised Clustering (K-Means): Partitions players into interpretable tactical
      roles (e.g., Rim Runners, Spot-Up Spacers, High-Volume Pull-Up Creators) without
      relying on rigid, outdated nominal positions (PG/SG/SF/PF/C).
    - Cluster Validation & Profiling: Evaluates cluster separation and summarizes
      archetype centroids to provide basketball-interpretable labels for partial pooling.

Key Outputs:
    - Standardized player feature matrices and fitted K-Means cluster assignments.
    - Archetype summary tables and diagnostic visualizations of tactical role centroids.
"""

import pandas as pd
import matplotlib.pyplot as plt
import arviz as az
import pymc as pm
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn import metrics
from sklearn.preprocessing import StandardScaler

from paths import AGGREGATES, ALIASES, MODELS
from data_exploration_functions import run_pca, compute_extra_parameters, run_kmeans, map_player_ids_to_canonical, plot_silhouette, plot_cluster_profiles_heatmap


# Load data
agg_df = pd.read_csv(AGGREGATES / 'acb_shotsaggregates_20252026.csv')
print('Available shots information per player:')
print(list(agg_df.columns))
#print(agg_df.head())

picks_df = pd.read_csv(AGGREGATES / 'acb_picksaggregates_20252026.csv')
print('Available picks information per player:')
print(list(picks_df.columns))

drives_df = pd.read_csv(AGGREGATES / 'acb_drivesaggregates_20252026.csv')
print('Available drives information per player:')
print(list(drives_df.columns))

##############################
### Solve player_id issues ###
##############################
# Take player_id, player_name to the common canonical_player_id,canonical_player_name
aliases_df = pd.read_csv(ALIASES)

# Option 1: map player_id to canonical_player_id, canonical_player_name. We need to compute the new values for the duplicated players
agg_df = map_player_ids_to_canonical(agg_df, aliases_df)

# Option 2: since duplicated players is a small number, we can drop them from the dataset. This is a simpler approach, but we lose some data.
# agg_df = agg_df[~agg_df['player_id'].isin(aliases_df['player_id'].values)]

################ Merge all datasets in a single dataframe
player_metadata = ['competition_id', 'competition_name', 'season_id', 'season_name', 'player_id', 'player_name', 'team_id', 'team_name']

missing_columns = set(player_metadata) - set(drives_df.columns)
if not missing_columns:
    print("All columns in player_metadata exist in drives_df.")
else:
    print(f"Missing columns from player_metadata in drives_df: {missing_columns}")

# Combine datasets
df_all = agg_df.merge(drives_df, on=player_metadata+['games_played', 'possessions_played'], how='left', validate='one_to_one')

## Same for picks data
missing_columns = set(player_metadata) - set(picks_df.columns)
if not missing_columns:
    print("All columns in player_metadata exist in picks_df.")
else:
    print(f"Missing columns from player_metadata in picks_df: {missing_columns}")
df_all = df_all.merge(picks_df, on=player_metadata+['games_played', 'possessions_played'], how='left', validate='one_to_one')

################ Compute extra parameters
agg_df = compute_extra_parameters(df_all)
print('\nComputed extra parameters')

################ Drop players with too low number of possesions played
# min_games = int(agg_df['games_played_agg'].quantile(.25))
# print(f"Dropping players with less than {min_games} games played")
# agg_df_min_games = agg_df[agg_df['games_played_agg'] >= min_games]
# print(f"Players dropped")

min_possessions = int(agg_df['possessions_played'].quantile(.25))
print(f"\nDropping players with less than {min_possessions} possessions played")
low_possessions_mask = agg_df['possessions_played'] < min_possessions
agg_df_min_games = agg_df[~low_possessions_mask]
print(f"Number of players dropped: ", low_possessions_mask.sum())
print(f"Number of players remaining: ", agg_df_min_games.shape[0])

################### KMeans for player similarities

# Pick player data
# '_rate' and '_percentage' mean the same, but percentage is multiplied by 100
parameters = ['attempts_per_100possession', # general shooting rate
              'fouled_fg_attempts_percentage',
              'three_attempts_percentage', 'rim_attempts_percentage', # shooting location preferences
              'zone_mid_range_attempts_percentage', 'zone_top_3_attempts_percentage', 'zone_corner_3_attempts_percentage',
              'zone_wing_3_attempts_percentage',
              'avg_attempts_distance', 'cl_average_attempts_percentage', 'cl_open_attempts_percentage', # shooting contest preferences
              'cl_light_attempts_percentage', 'cl_plus_attempts_percentage', 'cl_blocked_attempts_percentage',
              'assisted_percentage',
              'cns_attempt_rate', 'od_attempt_rate', 'short_midrange_paint_attempt_rate', 'long_midrange_attempt_rate', # kind of shot preferences
              'category_iso_rate', 'category_closeout_rate', 'category_pick_rate', 'fga_in_drive_percentage', # generated from drives
              'end_type_pullup_rate', 'end_type_shot_near_basket_rate', 'end_type_kickout_rate', 'total_drives_per_100possession', 'blowby_rate',
              'screener_ratio', 'handler_pass_to_screener_percentage', # generated from picks
              'handler_assist_opportunity_rate', 'screener_assist_opportunity_rate',
              'handler_2pt_per_pick_percentage', 'handler_3pt_per_pick_percentage', #'handler_fga_in_pick_percentage', 'screener_fga_in_pick_percentage'
              'screener_2pt_per_pick_percentage', 'screener_3pt_per_pick_percentage', 'screener_pass_to_screener_percentage',
              'handler_picks_per_100possession', 'screener_picks_per_100possession'
            ] # parameters should be ratios with shooting preferences information, not efficiency

print('\n')
for cst in ['catch_and_shoot', 'dribble_pull_up', 'dunk', 'floater', 'hook', 'layup', 'shake_and_raise', 'stepback', 'heave']: # add kind of shot preferences
    # Compute the percentage of attempts for each kind of shot based on the total number of attempts in the league
    attempt_ratio = agg_df[f'cst_{cst}_attempts'].sum() / agg_df[f'attempts'].sum()

    if attempt_ratio > 0.02: # only consider kind of shots that represent more than 2% of the total attempts in the league
        parameters.append(f'cst_{cst}_attempts_percentage')

    else:
        print(f"Skipping {cst} because it represents less than 2% of total attempts in the league")

# Pick player parameters for fit
player_agg = agg_df_min_games[parameters]

print("Number of parameters considered in player clustering:", len(parameters))

# Check how many nan are in each column
columns_with_nan_series = player_agg.isna().sum()[player_agg.isna().sum() != 0]
player_agg = player_agg.fillna(0.).values # replace NaN by 0 => No attempts performed on this category by the player
print("Filled NaN with 0")

########## K-Means pipeline

# Normalize player data
scaler = StandardScaler()
player_agg_scaled = scaler.fit_transform(player_agg)
X = player_agg_scaled

# Run PCA with the optimal number of parameters
player_agg_pca, pca = run_pca(player_agg_scaled, parameters, optimal_n_components = 13, show_scree=False) # 13 picks 80% of variance; 19 picks 90% of variance

# Run KMeans again with the optimal number of k
km = run_kmeans(player_agg_pca, optimal_k = 5, verbose = False, show_elbow=False, n_init=50, random_state=42) #n_init=50 and random_state assures reproducibility
# For k=5 there is an more equilibrated population of players in each cluster

# Extract labels of each player and append to the dataframe
labels = km.labels_
agg_df_min_games['cluster'] = labels

# Number of players in each label
print("Number of players (from posession-cleaned dataset) in each label: ", np.unique_counts(labels).counts)

## Assign a group to discarded players
df_discarded = agg_df[low_possessions_mask] # pick players with low possessions
df_discarded_filled = df_discarded.replace([np.inf, -np.inf], 0.0).fillna(0.0) # impute NaN and infinity values with 0
X_discarded = df_discarded_filled[parameters] # pick parameters
X_disc_scaled = scaler.transform(X_discarded) # transform values to mean=0, std=1
X_disc_pca = pca.transform(X_disc_scaled) # transform values to pca
df_discarded_filled['cluster'] = km.predict(X_disc_pca) # find cluster

# Join all players data
df_final = pd.concat([agg_df_min_games, df_discarded_filled]).sort_index()

# Run a Silhouette analysis to evaluate the quality of the clustering
plot_silhouette(np.vstack((player_agg_pca, X_disc_pca)), np.append(labels, km.predict(X_disc_pca)))

# Visualize cluster parameters with a heatmap
plot_cluster_profiles_heatmap(df_final, cluster_col='cluster')

# Number of players in each label
print("Number of players (from total dataset) in each label: ", np.unique_counts(df_final['cluster'].values).counts)

# Store player data with cluster
df_final.to_csv(MODELS / 'player_aggregates_clustered.csv')
print("Clustering stored.")