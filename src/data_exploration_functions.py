from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from paths import RESULTS
from groups import CLUSTER_NAMES

def plot_cluster_profiles_heatmap(df_players, cluster_col="cluster"):
  """Generate a heatmap of Z-scores, annotated with the real values, to identify

  the tactical roles of each cluster.
  """
  # 1. Selection of the key variables, grouped by tactical blocks
  key_features = [
      # Volume and general dynamics
      "attempts_per_100possession",
      "assisted_percentage",
      "avg_attempts_distance",
      "three_attempts_percentage",
      # Shot location
      "rim_attempts_percentage",
      "zone_mid_range_attempts_percentage",
      "zone_corner_3_attempts_percentage",
      "zone_top_3_attempts_percentage",
      # Mechanics and shot type
      "cst_catch_and_shoot_attempts_percentage",
      "cst_dribble_pull_up_attempts_percentage",
      "cst_layup_attempts_percentage",
      "cst_dunk_attempts_percentage",
      # Defensive pressure
      "cl_open_attempts_percentage",
      "cl_plus_attempts_percentage",
      # Creation: drives and picks
      "total_drives_per_100possession",
      "category_iso_rate",
      "category_closeout_rate",
      "screener_ratio",
      "handler_picks_per_100possession",
      "screener_picks_per_100possession",
  ]

  # Keep only those that exist in the DataFrame, for safety
  features_to_plot = [f for f in key_features if f in df_players.columns]

  # 2. Compute the real mean of each variable per cluster
  cluster_means = df_players.groupby(cluster_col)[features_to_plot].mean()
  cluster_counts = df_players[cluster_col].value_counts().sort_index()

  # 3. Compute the Z-scores with respect to the whole player population
  # This allows percentages and per-100-possession rates to be compared on the same colour scale
  global_mean = df_players[features_to_plot].mean()
  global_std = df_players[features_to_plot].std()
  cluster_zscores = (cluster_means - global_mean) / global_std

  # Transpose so that variables are on the Y axis and clusters on the X axis
  z_matrix = cluster_zscores.T
  real_matrix = cluster_means.T

  # 4. Clean, readable labels for the Y axis
  clean_labels = {
      "attempts_per_100possession": "Volume: FGA / 100 Poss",
      "assisted_percentage": "% Assisted FGM",
      "avg_attempts_distance": "Avg. Shot Distance (m)",
      "three_attempts_percentage": "3-Point Attempt Rate (3PAr)",
      "rim_attempts_percentage": "Zone: At Rim (<2m)",
      "zone_mid_range_attempts_percentage": "Zone: Mid-Range",
      "zone_corner_3_attempts_percentage": "Zone: Corner 3",
      "zone_top_3_attempts_percentage": "Zone: Top of the Key 3",
      "cst_catch_and_shoot_attempts_percentage": "Shot Type: Catch & Shoot",
      "cst_dribble_pull_up_attempts_percentage": "Shot Type: Dribble Pull-up",
      "cst_layup_attempts_percentage": "Shot Type: Layup",
      "cst_dunk_attempts_percentage": "Shot Type: Dunk",
      "cl_open_attempts_percentage": "Contest: Open Shot",
      "cl_plus_attempts_percentage": "Contest: Tightly Contested",
      "total_drives_per_100possession": "Drives / 100 Poss",
      "category_iso_rate": "Drive: Isolation (ISO)",
      "category_closeout_rate": "Drive: Closeout Attack",
      "screener_ratio": "Pick Role: Screener Ratio",
      "handler_picks_per_100possession": "Handler Picks / 100 Poss",
      "screener_picks_per_100possession": "Screener Picks / 100 Poss",
  }
  y_labels = [clean_labels.get(f, f) for f in features_to_plot]

  # X-axis labels including the size of each group (N)
  x_labels = [CLUSTER_NAMES.get(c, f"Group {c}").replace(" · ", " ").replace(" ", "\n") + f"\n(N = {cluster_counts[c]})"
              for c in cluster_means.index]

  # 5. Format the real numbers to show them inside each cell
  annot_matrix = real_matrix.copy().astype(str)
  for row in real_matrix.index:
    for col in real_matrix.columns:
      val = real_matrix.loc[row, col]
      # If it is a proportion between 0 and 1 (not distance or volume), show it as %
      if (
          "percentage" in row
          or "rate" in row
          or "ratio" in row
          and val <= 1.0
      ):
        # If it is already on a 0-100 scale leave it as is; if it is on 0-1, multiply by 100
        display_val = val * 100 if real_matrix.loc[row].max() <= 1.0 else val
        annot_matrix.loc[row, col] = f"{display_val:.1f}%"
      else:
        annot_matrix.loc[row, col] = f"{val:.1f}"

  # 6. Draw the heatmap
  plt.figure(figsize=(11, 10))
  ax = sns.heatmap(z_matrix,annot=annot_matrix,fmt="",cmap="RdBu_r",  # Red = high, above the mean; Blue = low
      center=0,vmin=-1.5,vmax=1.5,cbar_kws={"label": "Deviation with respect to ACB mean (Z-Score)"},
      linewidths=0.8,linecolor="white",)

  ax.set_xticklabels(x_labels, fontsize=11, fontweight="bold")
  ax.set_yticklabels(y_labels, fontsize=10, rotation=0)
  # plt.title("Tactical Shooting Profiles per Cluster (Color: Z-Score | Text: Real Value)", fontsize=13, fontweight="bold", pad=15,)

  # Horizontal lines to visually separate the tactical blocks
  for y_sep in [4, 8, 12, 14]:
    ax.axhline(y_sep, color="black", linewidth=1.5)

  plt.tight_layout()

  plt.savefig(RESULTS / 'cluster_profiles.png')
  plt.show()

def plot_silhouette(X, labels):
    from sklearn.metrics import silhouette_samples, silhouette_score
    import matplotlib.cm as cm

    n_clusters = len(np.unique(labels))
    silhouette_avg = silhouette_score(X, labels)

    print("\nSilhouette score for ", n_clusters, "clusters: ", silhouette_avg)

    sample_silhouette_values = silhouette_samples(X, labels)

    fig, ax1 = plt.subplots(1, 1)
    fig.set_size_inches(10, 5)

    ax1.set_xlim([-0.1, 1])
    ax1.set_ylim([0, len(X) + (n_clusters + 1) * 10])

    y_lower = 10
    for i in range(n_clusters):
        ith_cluster_silhouette_values = sample_silhouette_values[labels == i]
        ith_cluster_silhouette_values.sort()

        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper),
                          0, ith_cluster_silhouette_values,
                          facecolor=color, edgecolor=color, alpha=0.7)

        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))

        y_lower = y_upper + 10

    ax1.set_title("Silhouette plot for the clusters")
    ax1.set_xlabel("Silhouette coefficient values")
    ax1.set_ylabel("Cluster label")

    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([])
    ax1.set_xticks(np.arange(-0.1, 1.1, 0.2))

    plt.show()

def map_player_ids_to_canonical(df_players, df_mapping):

  # Cast ID columns to integer to guarantee consistent merging and grouping
  df_mapping["player_id"] = df_mapping["player_id"].astype(int)
  df_mapping["canonical_player_id"] = df_mapping["canonical_player_id"].astype(int)
  df_players = df_players.copy()
  df_players["player_id"] = df_players["player_id"].astype(int)

  # Identify 'total' rows across team_id or team_name (including NaN team_id)
  is_total_row = (df_players["team_id"].isna() | df_players["team_id"].astype(str).str.strip().str.lower().isin(["total", "tot", "-1", "0"])
          | df_players["team_name"].astype(str).str.strip().str.lower().isin(["total", "tot"]))
  players_with_total = set(df_players.loc[is_total_row, "player_id"])
  df_players = df_players[~df_players["player_id"].isin(players_with_total) | is_total_row].copy()

  # Map alias player_ids to their canonical_player_id, keeping original ID if unmapped
  df_merged = df_players.merge(df_mapping[["player_id", "canonical_player_id"]],
      on="player_id", how="left",)
  df_merged["canonical_player_id"] = df_merged["canonical_player_id"].fillna(df_merged["player_id"]).astype(int)

  parameters = df_players.columns

  # Precompute weighted numerators for average distance and points-per-shot metrics
  df_merged["sum_attempts_distance"] = df_merged["avg_attempts_distance"] * df_merged["attempts"]
  pps_cols = [c for c in parameters
      if c.endswith("points_per_shot") or c.endswith("points_per_shoot")]
  for col in pps_cols:
    att_col = (
        "attempts"
        if col == "points_per_shot"
        else col.replace("_points_per_shot", "").replace("_points_per_shoot", "") + "_attempts")
    if att_col in df_merged.columns:
      # Recover exact total points per category (filling NaNs with 0 for safe summation)
      df_merged[f"_tmp_pts_{col}"] = df_merged[col].fillna(0.0) * df_merged[att_col].fillna(0.0)

  # Build aggregation dictionary: keep metadata as 'first' and sum volume/count metrics
  agg_dict = {
      "competition_id": "first",
      "competition_name": "first",
      "season_id": "first",
      "season_name": "first",
      "player_name": "first",
      "team_id": "first",
      "team_name": "first",
      "games_played": "sum",
      "attempts": "sum",
      "possessions_played": "sum",
      "sum_attempts_distance": "sum",
      "mades": "sum",
      "total_points": "sum",
  }
  for col in df_merged.columns:
    if col.endswith(("attempts", "mades", "misses", "total_points")) or col.startswith("_tmp_pts_"):
      agg_dict[col] = "sum"

  # Consolidate rows by canonical_player_id ('player_id' is dropped automatically as it is not in agg_dict)
  df_consolidated = df_merged.groupby("canonical_player_id", as_index=False
  ).agg(agg_dict).rename(columns={"canonical_player_id": "player_id"})

  # Recompute global metrics and eFG% across shot contexts
  df_consolidated["avg_attempts_distance"] = df_consolidated["sum_attempts_distance"] / df_consolidated["attempts"]
  df_consolidated["fg_percentage"] = df_consolidated["mades"] / df_consolidated["attempts"]
  df_consolidated["fouled_fg_percentage"] = df_consolidated["fouled_fg_mades"] / df_consolidated["fouled_fg_attempts"]

  for cl in ["", "contested_", "uncontested_", "cns_", "od_"]:
    df_consolidated[f"{cl}efg_percentage"] = (
        df_consolidated[f"{cl}mades"] + 0.5 * df_consolidated[f"{cl}three_mades"]
    ) / df_consolidated[f"{cl}attempts"]
  df_consolidated["points_per_shot"] = df_consolidated["total_points"] / df_consolidated["attempts"]
  df_consolidated["three_pa_rate"] = df_consolidated["three_attempts"] / df_consolidated["attempts"]

  # Recompute exact weighted points per shot / shoot and clean up temporary columns
  for col in pps_cols:
    tmp_col = f"_tmp_pts_{col}"
    if tmp_col in df_consolidated.columns:
      att_col = (
          "attempts"
          if col == "points_per_shot"
          else col.replace("_points_per_shot", "").replace(
              "_points_per_shoot", ""
          )
          + "_attempts"
      )
      df_consolidated[col] = df_consolidated[tmp_col] / df_consolidated[att_col]
      df_consolidated.drop(columns=[tmp_col], inplace=True)

  # Create temporary alias columns required by generic percentage/rate naming conventions
  df_consolidated["fg_mades"] = df_consolidated["mades"]
  df_consolidated["fg_attempts"] = df_consolidated["attempts"]
  for param in ["two", "three"]:
    df_consolidated[f"{param}_pt_mades"] = df_consolidated[f"{param}_mades"]
    df_consolidated[f"{param}_pt_attempts"] = df_consolidated[
        f"{param}_attempts"
    ]

  # Single pass over parameters to recompute all remaining *_fg_percentage, *_percentage, and *_attempt_rate columns
  complementary_pairs = {
      "cns": "od",
      "od": "cns",
      "contested": "uncontested",
      "uncontested": "contested",
  }
  for parameter in parameters:
    if parameter.endswith("_fg_percentage"):
      prefix = parameter.replace("_fg_percentage", "")
      mades_col, attempts_col = f"{prefix}_mades", f"{prefix}_attempts"
      if mades_col in df_consolidated.columns and attempts_col in df_consolidated.columns:
        df_consolidated[parameter] = df_consolidated[mades_col] / df_consolidated[attempts_col]
    elif "efg" in parameter or "_fg_" in parameter:
      continue
    elif parameter.endswith("_attempt_rate"):
      shot_param = parameter.replace("_attempt_rate", "")
      # Use paired total as denominator for complementary shot types, otherwise global attempts
      if shot_param in complementary_pairs:
        denom = df_consolidated[f"{shot_param}_attempts"] + df_consolidated[f"{complementary_pairs[shot_param]}_attempts"]
      else:
        denom = df_consolidated["attempts"]

      df_consolidated[parameter] = df_consolidated[f"{shot_param}_attempts"] / denom

    elif parameter.endswith("_percentage"):
      shot_param = parameter.replace("_percentage", "")
      df_consolidated[parameter] = df_consolidated[f"{shot_param}_mades"] / df_consolidated[f"{shot_param}_attempts"]

  # Drop helper columns no longer needed
  helper_cols = ["sum_attempts_distance", "fg_mades", "fg_attempts", "two_pt_mades",
        "two_pt_attempts", "three_pt_mades", "three_pt_attempts",]
  df_consolidated.drop(columns=helper_cols, inplace=True)

  ##### Validation Checks #####
  # Identify all player IDs involved in the alias mapping (both source and canonical)
  mapped_ids = set(df_mapping["player_id"]).union(
      set(df_mapping["canonical_player_id"])
  )
  unmapped_df = df_players[~df_players["player_id"].isin(mapped_ids)]

  # Warn if any unmapped player_id still appears multiple times in df_players
  id_counts = unmapped_df["player_id"].value_counts()
  extra_duplicates = id_counts[id_counts > 1]
  if not extra_duplicates.empty:
    print(
        f"[WARNING] There are {len(extra_duplicates)} UNMAPPED players that have"
        " multiple rows in df_players:"
    )
    print(
        unmapped_df[unmapped_df["player_id"].isin(extra_duplicates.index)][
            ["player_id", "player_name", "team_name", "games_played"]
        ]
    )
    print("-" * 60)

  # Select first 50 strictly single-row unmapped players and align with consolidated output
  single_row_ids = id_counts[id_counts == 1].index
  unmapped_orig = (
      unmapped_df[unmapped_df["player_id"].isin(single_row_ids)]
      .head(50)
      .sort_values("player_id")
      .reset_index(drop=True)
  )
  unmapped_cons = (
      df_consolidated[
          df_consolidated["player_id"].isin(unmapped_orig["player_id"])
      ]
      .sort_values("player_id")
      .reset_index(drop=True)
  )
  assert len(unmapped_orig) == len(
      unmapped_cons
  ), f"Different lengths: {len(unmapped_orig)} vs {len(unmapped_cons)}"

  # Compare every column between original and consolidated dataframes for single-row players
  diff_cols = []
  for col in df_players.columns:
    if col not in unmapped_cons.columns:
      print(f"[MISSING COLUMN] Column '{col}' does not exist in df_consolidated.")
      diff_cols.append(col)
      continue
    s_orig, s_cons = unmapped_orig[col], unmapped_cons[col]
    if pd.api.types.is_numeric_dtype(s_orig):
      equal_mask = np.isclose(
          s_orig.fillna(0), s_cons.fillna(0), rtol=1e-5, atol=1e-6
      ) & (s_orig.isna() == s_cons.isna())
    else:
      equal_mask = (s_orig == s_cons) | (s_orig.isna() & s_cons.isna())
    if not equal_mask.all():
      print(f"[DIFFERENCE] Column '{col}': {(~equal_mask).sum()} of {len(unmapped_orig)} players do not match.")
      diff_cols.append(col)

  if not diff_cols:
    print("All columns values from consolidated dataframe coincide with those in the original dataframe.")

  # Check if there are any columns in df_consolidated not present in the original df_players
  added_cols = set(df_consolidated.columns) - set(df_players.columns)
  missing_cols = set(df_players.columns) - set(df_consolidated.columns)
  assert not added_cols and not missing_cols, (f"Column mismatch -> Added: {added_cols} | Missing: {missing_cols}")

  # df_consolidated.to_csv("jugadors_consolidat.csv", index=False)
  print(f"Initial players: {len(df_players)}")
  print(f"Duplicated inputs: {len(df_mapping)}")
  print(f"Unique consolidated players: {len(df_consolidated)}")
  print("Columns in the consolidated dataframe:", df_consolidated.shape)
  print("Original columns in the input dataframe:", df_players.shape)

  return df_consolidated

def run_pca(X, params, optimal_n_components = 12, show_scree = True):
    # Run a PCA to reduce dimensionality
    pca = PCA(n_components=len(params))
    pca.fit(X)

    # Scree Plot to show how many components are needed to explain which % of variance
    if show_scree:
        var_individual = pca.explained_variance_ratio_ * 100
        var_acumulada = np.cumsum(var_individual)
        plt.figure(figsize=(10, 5))
        plt.bar(range(1, len(params) + 1), var_individual, alpha=0.6, align="center", label="Individual variance (%)")
        plt.step(range(1, len(params) + 1), var_acumulada, where="mid", label="Cumulative variance (%)",
                 color="red", )  # Cumulative line
        plt.axhline(y=80, color="grey", linestyle="--", label="80% variance threshold", )
        plt.axhline(y=90, color="grey", linestyle="--", label="90% variance threshold", )
        plt.ylabel("Percentage of explained variance")
        plt.xlabel("Number of principal components")
        plt.xticks(range(1, len(params) + 1))
        plt.title("Scree Plot - Component selection")
        plt.legend(loc="best")
        plt.grid(axis="y", linestyle=":", alpha=0.7)
        # plt.savefig('../results/ML/PCA_scree_plot.png', dpi=300, bbox_inches='tight')
        plt.show()

    # Run PCA again with the optimal number of parameters
    pca = PCA(n_components=optimal_n_components)
    X_transformed = pca.fit_transform(X)

    return X_transformed, pca

def run_kmeans(X, optimal_k = 5, verbose = True, show_elbow = True, n_init=50, random_state=42):
    # Run the elbow method to find the optimal number of clusters in KMeans
    distortions = []
    inertias = []
    mapping1 = {}
    mapping2 = {}
    K = range(1, 15)

    for k in K:  # optimum seems to be k=5.
        kmeanModel = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(X)

        distortions.append(sum(np.min(cdist(X, kmeanModel.cluster_centers_, 'euclidean'), axis=1) ** 2) / X.shape[0])

        inertias.append(kmeanModel.inertia_)

        mapping1[k] = distortions[-1]
        mapping2[k] = inertias[-1]

    if verbose:
        print("Distortion values:")
        for key, val in mapping1.items():
            print(f'{key} : {val}')

        print("Inertia values:")
        for key, val in mapping2.items():
            print(f'{key} : {val}')


    if show_elbow:
        fig, axs = plt.subplots(ncols=1, nrows=2, sharex=True)
        plt.subplots_adjust(hspace=0)
        axs = axs.flatten()

        axs[0].plot(K, distortions, 'bx-')
        axs[0].set_ylabel('Distortion')

        axs[1].plot(K, inertias, 'bx-')
        axs[1].set_xlabel('Number of Clusters (k)')
        axs[1].set_ylabel('Inertia')

        plt.show()

    km = KMeans(n_clusters=optimal_k, random_state=random_state, n_init=n_init)
    km.fit(X)

    return km

def compute_extra_parameters(df):
    # Totals from the dataset's own columns. The cns/od split and the contested/uncontested split are two ways of
    # dividing the same shots, so adding all four counted every shot twice. These columns are not used in the clustering.
    df['field_goals_made'] = df['mades']
    df['three_made'] = df['three_mades']
    df['field_goals_attempts'] = df['attempts']
    df['expected_field_goals'] = (df['field_goals_made'] + 0.5 * df['three_made']) / df[
        'field_goals_attempts']  # effective field-goal percentage

    df['true_shooting_percentage'] = df['total_points']  # total points (no free throws here, so not a true shooting %)

    # Parameters with respect the total number of attempts
    df['three_attempts_percentage'] = df['three_attempts'] / df['attempts'] * 100
    df['two_attempts_percentage'] = df['two_attempts'] / df['attempts'] * 100
    df['rim_attempts_percentage'] = df['rim_attempts'] / df['attempts'] * 100
    df['zone_mid_range_attempts_percentage'] = df['zone_mid_range_attempts'] / df['attempts'] * 100
    df['assisted_percentage'] = df['assisted_mades'] / df['attempts'] * 100
    df['attempts_per_100game'] = df['attempts'] / df['games_played'] * 100
    df['fouled_fg_attempts_percentage'] = df['fouled_fg_attempts'] / df['attempts'] * 100

    df['fga_in_drive_percentage'] = df['fga_in_drive'] / df['total_drives'] * 100

    # Off-dribble preferences
    df['od_attempts_percentage'] = df['od_attempts'] / df['attempts']
    df['cns_attempts_percentage'] = df['cns_attempts'] / df['attempts']

    # Shot type preferences
    for cst in ['catch_and_shoot', 'dribble_pull_up', 'dunk', 'floater', 'heave', 'hook', 'layup', 'leaner', 'lob',
                'off_move', 'post_fadeaway', 'shake_and_raise', 'stepback', 'tip']:
        df[f'cst_{cst}_attempts_percentage'] = df[f'cst_{cst}_attempts'] / df['attempts'] * 100
        df[f'cst_{cst}_mades_percentage'] = df[f'cst_{cst}_mades'] / df[f'cst_{cst}_attempts'] * 100

    df['cst_dunk_attempts_percentage'] = df['cst_dunk_attempts'] / df['attempts']

    # 3-pointer zone preferences
    df['zone_wing_3_attempts'] = df['zone_wing_3_left_attempts'] + df['zone_wing_3_right_attempts']
    df['zone_wing_3_mades'] = df['zone_wing_3_left_mades'] + df['zone_wing_3_right_mades']
    df['zone_wing_3_total_points'] = df['zone_wing_3_left_total_points'] + df[
        'zone_wing_3_right_total_points']
    df['zone_wing_3_attempts_percentage'] = df['zone_wing_3_attempts'] / df['three_attempts']
    df['zone_corner_3_attempts'] = df['zone_corner_3_left_attempts'] + df['zone_corner_3_right_attempts']
    df['zone_corner_3_mades'] = df['zone_corner_3_left_mades'] + df['zone_corner_3_right_mades']
    df['zone_corner_3_total_points'] = df['zone_corner_3_total_points'] + df['zone_corner_3_total_points']
    df['zone_corner_3_attempts_percentage'] = df['zone_corner_3_attempts'] / df['three_attempts']
    df['zone_top_3_attempts_percentage'] = df['zone_top_3_attempts'] / df['three_attempts']

    df['attempts_per_100possession'] = df['attempts'] / df['possessions_played'] * 100
    df['three_attempts_per_100possession'] = df['three_attempts'] / df['possessions_played'] * 100

    # Contest level parameters
    for cl in ['open', 'light', 'average', 'plus', 'blocked']:
        df[f'cl_{cl}_attempts_percentage'] = df[f'cl_{cl}_attempts'] / df['attempts'] * 100
        df[f'cl_{cl}_mades_percentage'] = df[f'cl_{cl}_mades'] / df[f'cl_{cl}_attempts'] * 100

    # Picks parameters
    df['handler_picks_per_100possession'] = df['handler_total_picks'] / df['possessions_played'] * 100
    df['screener_picks_per_100possession'] = df['screener_total_picks'] / df['possessions_played'] * 100
    df['screener_ratio'] = df['screener_total_picks'] / ( df['screener_total_picks'] + df['handler_total_picks']) # how often the player is screener or handler
    for handler in ['shot_taken', 'pass_to_screener', 'fga_in_pick', 'score_3pt', 'assist_to_screener']:
        df[f'handler_{handler}_percentage'] = df[f'handler_{handler}'] / df['handler_total_picks'] * 100
    for screener in ['score_3pt', 'score_2pt', 'pass_to_screener', 'fga_in_pick', 'shot_taken', 'assist_to_screener']:
        df[f'screener_{screener}_percentage'] = df[f'screener_{screener}'] / df['screener_total_picks'] * 100
    df['screener_score_at_middle_percentage'] = df['screener_score_at_middle'] / df['screener_total_picks'] * 100
    df['screener_score_at_stepUp_percentage'] = df['screener_score_at_stepUp'] / df['screener_total_picks'] * 100
    df['screener_score_at_wing_percentage'] = df['screener_score_at_wing'] / df['screener_total_picks'] * 100

    df['handler_shot_taken_per_pick_percentage'] = (df['handler_shot_taken'])/ df['handler_total_picks'] * 100 # how many times the handlers attempts a shot after a pick
    df['screener_shot_per_pick_percentage'] = (df['screener_shot_taken']) / df['screener_total_picks'] * 100
    df['handler_2pt_per_pick_percentage'] = (df['handler_score_2pt'] + df['handler_miss_2pt']) / (df['handler_total_picks']) * 100 # how often the handler attempts a 2pt shot when they decide to shoot after a pick
    df['screener_2pt_per_pick_percentage'] = (df['screener_score_2pt'] + df['screener_miss_2pt']) / (df['screener_total_picks']) * 100
    df['handler_3pt_per_pick_percentage'] = (df['handler_score_3pt'] + df['handler_miss_3pt']) / (df['handler_total_picks']) * 100 # how often the handler attempts a 3pt shot when they decide to shoot after a pick
    df['screener_3pt_per_pick_percentage'] = (df['screener_score_3pt'] + df['screener_miss_3pt']) / (df['screener_total_picks']) * 100
    df['total_picks_per_100possession'] = (df['screener_total_picks'] + df['handler_total_picks']) / df['possessions_played'] * 100

    df['total_drives_per_100possession'] = df['total_drives'] / df['possessions_played'] * 100
    return df