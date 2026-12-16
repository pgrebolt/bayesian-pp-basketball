"""shot_viz.py

Visualisation module for the Shot Quality analysis (PyMC + mplbasketball).
"""
import os.path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import arviz as az
from pathlib import Path

from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
from scipy.stats import pearsonr

import ast

from paths import RESULTS
from groups import CLUSTER_NAMES
results_path = RESULTS

def check_colinearity(data, POI, plot_matrix=True):
    # Compute correlation between parameters
    corr = data[POI].astype(float).corr()

    # Identify and print those parameters with high correlation
    high = np.where((corr.abs() > 0.70) & (corr.abs() < 1.0))
    for i, j in zip(*high):
        if i < j:
            print(f"High colinearity: {POI[i]} <-> {POI[j]}")

    # Plot and save correlation matrix
    if plot_matrix:
        plt.matshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation")
        for i in range(len(POI)):
            for j in range(len(POI)):
                plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
        plt.xticks(np.arange(len(POI)), labels=POI, rotation=90)
        plt.yticks(np.arange(len(POI)), labels=POI, rotation=0)
        plt.savefig(results_path / 'colinearity.png', dpi=300, bbox_inches='tight')
        plt.show()

def plot_corner(trace, var_names = ['intercept', 'betas']):
    # Use ArviZ to plot the corner plot. Add customizing figure lines in this function
    az.plot_pair(trace, var_names=var_names, kind="kde", marginals=True, divergences=True,)
    plt.show()

def plot_posterior_predictive_check(ppc):
    # Use ArviZ to plot posterior predictive check. Not really useful in binary outcomes
    az.plot_ppc(ppc, data_pairs={"y": "y"}, kind="cumulative")
    plt.show()

def reliability_diagram(average, profile, y_obs):
  """Plot a Posterior Predictive Check (PPC) comparing simulated overall shooting rates.

  Compares the distribution of simulated league-wide field-goal percentages across
  all MCMC posterior predictive draws against the actual observed shooting rate.

  Interpretation:
    - Centering (Calibration): The histograms should be centered on the vertical
      dashed line (actual observed rate). Offset peaks indicate systematic bias.
    - Spread (Uncertainty): Histogram width reflects predictive variance across
      MCMC draws; a narrower distribution centered on the true value indicates a
      better-calibrated, higher-precision model.
  """
  # Extract posterior predictive binary shot samples: shape (chains, draws, n_shots)
  y_sims_avg = average.posterior_predictive["y"].values
  y_sims_prof = profile.posterior_predictive["y"].values

  # Compute overall simulated field-goal percentage (%) for each of the 4,000 MCMC draws
  taxa_avg = y_sims_avg.mean(axis=-1).flatten() * 100
  taxa_prof = y_sims_prof.mean(axis=-1).flatten() * 100

  # Compute actual observed shooting percentage (handles both Pandas and NumPy inputs)
  taxa_real = np.asarray(y_obs).ravel().mean() * 100

  ### Plot figure
  plt.figure(figsize=(8, 4.5), dpi=150)

  # Use identical bin edges for both models to ensure direct visual comparability
  bins = np.linspace(min(taxa_avg.min(), taxa_prof.min()) - 0.5,
      max(taxa_avg.max(), taxa_prof.max()) + 0.5,30,)

  # Plot simulated shooting rate distributions for the baseline (complete pooling) and hierarchical models
  plt.hist(taxa_avg,
      bins=bins, color="#9ECAE1", edgecolor="red", histtype='step', linewidth=2,
      alpha=0.55, label=f"Average player (mean: {taxa_avg.mean():.1f}%)",)
  plt.hist(taxa_prof,
      bins=bins, color="#2171B5", edgecolor="blue", histtype='step', linewidth= 2,
      alpha=0.55, label=f"With profile (mean: {taxa_prof.mean():.1f}%)",)

  plt.axvline(taxa_real, color="#E6550D", lw=2.2, linestyle="--",
      label=f"Real ({taxa_real:.1f}%)",)

  plt.xlabel("Simulated gloabal efficiency (%)")
  plt.ylabel("Frequency (MCMC simulations)")
  plt.grid(alpha=0.25)
  plt.legend()
  plt.tight_layout()
  plt.savefig(results_path / 'reliability_diagram.png', dpi=300, bbox_inches='tight')
  plt.show()

####################################################################################

def evaluate_features_bayesian(profile, features):
  """Summarize posterior feature relevance and cross-archetype heterogeneity.

  Computes league-wide effect size (mean, SD, t-equivalent), Probability of
  Direction (pd), 94% Highest Density Interval (HDI), and inter-group slope
  dispersion (sigma_group_mean) to guide Bayesian feature selection.

  Feature pruning rules:
    - pd (%) > 95% (and |t_equiv| > 1.7): Clearly relevant global effect. Retain.
    - pd (%) < 80% and sigma_group_mean < 0.08: Negligible global effect and
      minimal variation across archetypes. Strong candidate for removal.
    - pd (%) < 80% but sigma_group_mean > 0.15: Warning — near-zero league mean
      may mask opposing signs across profiles (e.g., positive for Rim Runners,
      negative for Spot-up Spacers). Retain to preserve archetype differentiation.
  """
  # Flatten posterior draws across chains for global slopes and group-level dispersions
  betas = profile.posterior["betas"].values.reshape(-1, len(features))  # (draws, features)
  sigmas = profile.posterior["sigma_betas"].values.reshape(-1, len(features))

  rows = []
  for idx, feat in enumerate(features):
    b_samples = betas[:, idx]
    s_samples = sigmas[:, idx]

    # Posterior mean, standard deviation, and standardized effect size (t-value equivalent)
    mean_val = b_samples.mean()
    sd_val = b_samples.std()
    t_equiv = mean_val / sd_val  # Equivalent to the t-value

    # Probability of Direction (pd): proportion of posterior draws sharing the median's sign
    med_val = np.median(b_samples)
    if med_val >= 0:
      pd_val = (b_samples > 0).mean() * 100
    else:
      pd_val = (b_samples < 0).mean() * 100

    # HDI 94%
    hdi_lo, hdi_hi = az.hdi(b_samples, hdi_prob=0.94)

    # Save data for each feature
    rows.append({
        "feature": feat,
        "mean": mean_val,
        "sd": sd_val,
        "t_equiv (mean/sd)": t_equiv,
        "pd (%)": pd_val,
        "hdi_3%": hdi_lo,
        "hdi_97%": hdi_hi,
        "sigma_group_mean": s_samples.mean(),
    })

  df_eval = pd.DataFrame(rows).set_index("feature")
  # Rank features by absolute standardized effect size (|t_equiv|)
  return df_eval.reindex(
      df_eval["t_equiv (mean/sd)"].abs().sort_values(ascending=False).index
  )

def plot_pooling_impact(average, profile, FEATURES, group, X_matrix, labels, y):
    """Compare complete-pooling (average) vs. partial-pooling (profile) predictions per archetype.

   Prints, per archetype, the percentage-point shift in P(make) gained by knowing the shooter's profile on
  the same shots (94% credible interval), and draws the figure used in the README.

  Interpretation:
    - Left panel (Forest Plot): weight of each feature on the logit (per 1 SD, 94% HDI) for the average
      player and for the population level of the profile model. Intervals excluding 0 mark the features
      that shape the outcome of a shot.
    - Right panel (Calibration Bars): Compares predicted vs. actual conversion rates
      per archetype. The dark-blue bars ("With profile") should closely match the
      orange bars ("Real"), correcting under/over-estimation by the average model.
    """
    # Before / after knowing the profile, on the real shots of each profile (percentage points)
    post_avg = average.posterior
    a_avg = post_avg['intercept'].values.reshape(-1)
    b_avg = post_avg['betas'].values.reshape(-1, len(FEATURES))
    eta_avg = a_avg[:, None] + b_avg @ X_matrix.T  # inferred log-probability estimator
    p_avg = 1 / (1 + np.exp(-eta_avg))  # probability of scoring each shot, based on average model

    post_prof = profile.posterior
    a_prof = post_prof['alpha_group'].values.reshape(-1, len(labels))  # (draws, groups)
    b_prof = post_prof['betas_group'].values.reshape(-1, len(labels), len(FEATURES))  # (draws, groups, features)
    # Compute eta_prof for each shot based on shooting group: (draws, shots)
    eta_prof = a_prof[:, group] + np.einsum("dsf,sf->ds", b_prof[:, group, :], X_matrix)
    p_prof = 1 / (1 + np.exp(-eta_prof))

    # Compute profile metrics
    rows = []
    for i, lab in enumerate(labels):
        m = group == i  # pick group
        diff = 100 * (p_prof[:, m] - p_avg[:, m]).mean(axis=1)  # one value per draw
        lo, hi = np.percentile(diff, [3, 97])
        rows.append({"profile": lab, "shots": int(m.sum()), "made": y[m].mean(), "p_average_player": p_avg[:, m].mean(),
                     "p_with_profile": p_prof[:, m].mean(), "change_pp": diff.mean(), "lo": lo, "hi": hi})
    table = pd.DataFrame(rows).set_index("profile")
    print(table.round(3).to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
    yy = np.arange(len(table))
    # Left: weights of the features (forest plot), average player and profile model
    az.plot_forest([average, profile], model_names=["Average player", "Average model"], var_names=["betas"],
                   combined=True, hdi_prob=0.94, ax=ax1)
    fig.canvas.draw()
    ax1.set_yticklabels([t.get_text().split("[")[-1].rstrip("]") for t in ax1.get_yticklabels()], fontsize=8)
    ax1.axvline(0, ls="--", c="grey")
    ax1.set_xlabel("Weight on the logit (per 1 SD, 94% HDI)")
    ax1.set_title("Weight of each feature", fontweight="bold", fontsize=10)
    w = 0.27
    ax2.bar(yy - w, 100 * table["p_average_player"], w, label="Average player", color="#9ECAE1")
    ax2.bar(yy, 100 * table["p_with_profile"], w, label="With profile", color="#2171B5")
    ax2.bar(yy + w, 100 * table["made"], w, label="Real", color="#E6550D")
    ax2.set_xticks(yy, [f"{l}\n({n} shots)" for l, n in zip(table.index, table["shots"])], fontsize=7, rotation=20)
    ax2.set_ylabel("Make rate (%)")
    ax2.legend(fontsize=8)
    ax2.set_title("Shots of each profile", fontweight="bold", fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_path / "bayesian_profile.png")
    print("Saved", results_path / "bayesian_profile.png")
    plt.show()


def add_model_columns(shots_df):
    """Add additional metrics for each shot
    """
    # The effect of distance is steep near the rim and flat far from it
    shots_df['log_distance'] = np.log1p(shots_df['distance'])
    # Missing when the ball never left the shooter before the shot (long dribble): typical value
    for col in ['ball_angle_xy', 'ball_angle_z']:
        shots_df[col] = shots_df[col].fillna(shots_df[col].median())
    # Does pressure hurt more near the rim or far from it? Product of the two standardised features
    z = lambda c: (shots_df[c] - shots_df[c].mean()) / shots_df[c].std()
    shots_df['def_time_x_dist'] = z('def_time_to_shooter') * z('log_distance')

    shots_df['closest_def_reaching_time'] = np.where(shots_df['closest_def_speed'] == 0, 0, shots_df['closest_def_dist'] / (shots_df['closest_def_speed']))
    # shots_df['defender_to_shooter_time'] = shots_df['releaseTime'] - shots_df['closest_def_reaching_time']
    shots_df['defender_to_shooter_time'] = shots_df['releaseTime'] - shots_df['def_time_to_shooter']

    # Legacy parameters
    shots_df['distance_2'] = shots_df['distance'] * shots_df['distance']  # shot distance squared
    shots_df['closest_def_arrival_time'] = shots_df['closestDefDist'] / shots_df['closest_def_speed']
    shots_df['inter_dist_def'] = shots_df['distance'] * shots_df[
        'closestDefDist']  # Gemini says this should be computed with the individually standardised values
    shots_df['is_layup'] = shots_df['shotType'] == 'layup'
    shots_df['is_jumper'] = shots_df['shotType'] == 'jumper'
    shots_df['is_post'] = shots_df['shotType'] == 'post'
    shots_df['is_floater'] = shots_df['shotType'] == 'floater'
    shots_df['is_heave'] = shots_df['shotType'] == 'heave'
    shots_df['is_tight'] = shots_df['closestDefDist'] < 1.2
    shots_df['is_open'] = (shots_df['closestDefDist'] >= 1.2) * (shots_df['closestDefDist'] < 2.)
    shots_df['is_free'] = shots_df['closestDefDist'] >= 2.0

    return shots_df

def plot_forest(average, profile, var_names=["betas"],
    model_names=["Average player", "With profile (Hierarchical)"],):

  axes = az.plot_forest([average, profile], model_names=model_names,
      var_names=var_names, combined=True, hdi_prob=0.94,)

  # Continuous features are standardised (effect per 1 SD), binary ones are not (effect from 0 to 1):
  # their sizes cannot be compared with each other
  ax = axes[0]

  plt.gcf().canvas.draw()
  labels = [t.get_text() for t in ax.get_yticklabels()]

  # Clean the variable name ("betas[dist]" -> "dist (per 1 SD)")
  clean_labels = []
  for l in labels:
      if "[" in l and "]" in l:
          feat_name = l.split("[")[-1].rstrip("]")
          clean_labels.append(f"{feat_name} (per 1 SD)")
      else:
          clean_labels.append(l)

  ax.set_yticklabels(clean_labels)
  ax.axvline(0, linestyle="--", linewidth=2, c="grey")
  ax.set_title("Efect of posterior on logit, for the average player (94% HDI)")
  plt.tight_layout()
  plt.savefig(results_path / 'forest_plot.png', dpi=300, bbox_inches='tight')
  plt.show()

def plot_forest_group(profile, average=None, var_names=["betas_group"]):
  """
    Show the forest plot broken down by archetype (Cluster_0 ... Cluster_4).
    Optionally, if `average` is passed, mark the baseline model value with grey dots.
    """
  axes = az.plot_forest(profile, var_names=var_names, combined=True,
      hdi_prob=0.94,figsize=(9, 13),)

  ax = axes[0]
  plt.gcf().canvas.draw()
  labels = [t.get_text() for t in ax.get_yticklabels()]

  # Format "betas_group[Cluster_0, dist]" -> "dist | Cluster_0"
  clean_labels = []
  for l in labels:
    if "[" in l and "]" in l:
      inside = l.split("[")[-1].rstrip("]")
      parts = [p.strip() for p in inside.split(",")]
      if len(parts) == 2:
        grp, feat = parts
        clean_labels.append(f"{feat}  |  {grp}")
      else:
        clean_labels.append(inside)
    else:
      clean_labels.append(l)

  ax.set_yticklabels(clean_labels, fontsize=8.5)
  ax.axvline(0, linestyle="--", linewidth=1.8, c="grey")
  ax.set_title("Efect of posterior on logit, per archetype (94% HDI)")
  ax.grid(axis="y", linestyle=":", alpha=0.4)
  plt.tight_layout()
  plt.savefig(results_path / 'forest_plot_groups.png', dpi=300, bbox_inches='tight')


def plot_calibration_curve(average, profile, X_matrix, y_obs, group, n_bins=8, results_path=None):
  """Plot a quantile-binned calibration curve (reliability diagram) and prediction histogram.

  Compares predicted make probabilities against actual observed conversion rates across
  equal-sized quantile bins for both the complete-pooling (average) and partial-pooling
  (profile) models, reporting their overall Brier Scores.

  Interpretation:
    - Top panel (Calibration Curve): Points lying close to the dashed diagonal (y = x)
      indicate well-calibrated probabilities (e.g., shots predicted at 40% actually go in
      40% of the time). Points above the diagonal indicate under-confidence; points below
      indicate over-confidence.
    - Bottom panel (Sharpness Histogram): Shows the spread of predicted probabilities.
      A wider distribution (darker blue) means the profile-aware model can separate easy
      high-percentage looks from tough low-percentage shots rather than clustering all
      predictions near the league mean.
  """
  X_arr = np.asarray(X_matrix, dtype="float64")
  y_arr = np.asarray(y_obs, dtype="int32").ravel()
  group_idx = np.asarray(group, dtype="int32").ravel()

  # Compute posterior mean make probabilities for the complete-pooling model (average)
  post_avg = average.posterior
  a_avg = post_avg["intercept"].values.reshape(-1)
  b_avg = post_avg["betas"].values.reshape(-1, X_arr.shape[1])
  eta_avg = a_avg[:, None] + b_avg @ X_arr.T
  p_avg_mean = (1 / (1 + np.exp(-eta_avg))).mean(axis=0)

  # Compute posterior mean make probabilities for the partial-pooling model (profile)
  post_prof = profile.posterior
  n_groups = post_prof["alpha_group"].shape[-1]
  a_prof = post_prof["alpha_group"].values.reshape(-1, n_groups)
  b_prof = post_prof["betas_group"].values.reshape(-1, n_groups, X_arr.shape[1])
  eta_prof = a_prof[:, group_idx] + np.einsum("dsf,sf->ds", b_prof[:, group_idx, :], X_arr)
  p_prof_mean = (1 / (1 + np.exp(-eta_prof))).mean(axis=0)

  # Compute quantile-binned calibration curves (ensures roughly equal shot counts per bin)
  true_avg, pred_avg = calibration_curve(y_arr, p_avg_mean, n_bins=n_bins, strategy="quantile")
  true_prof, pred_prof = calibration_curve(y_arr, p_prof_mean, n_bins=n_bins, strategy="quantile")

  # Compute quantitative calibration metric (Brier Score: lower is better)
  brier_avg = brier_score_loss(y_arr, p_avg_mean)
  brier_prof = brier_score_loss(y_arr, p_prof_mean)

  # Build two-panel figure: calibration curve (top) and prediction distribution (bottom)
  fig, (ax1, ax2) = plt.subplots(2,1, figsize=(7.5, 6.5), dpi=150,
      gridspec_kw={"height_ratios": [3, 1]}, sharex=True,)

  # Upper panel: calibration curve
  ax1.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
  ax1.plot(pred_avg, true_avg, marker="s", lw=2, color="#6BAED6", label=f"Average player (Brier: {brier_avg:.4f})",)
  ax1.plot(pred_prof, true_prof, marker="o", lw=2.2, color="#08519C", label=f"With profile (Brier: {brier_prof:.4f})",)

  ax1.set_ylabel("Real observed frequency")
  ax1.legend(loc="upper left", fontsize=9)
  ax1.grid(alpha=0.3)
  ax1.set_ylim(0, 1)
  ax1.set_xlim(0, 1)

  # Bottom panel: Histogram of predicted probabilities showing model sharpness/resolution
  bins_hist = np.linspace(0, 1, 25)
  ax2.hist(p_avg_mean, bins=bins_hist, color="#9ECAE1", alpha=0.6, label="Average player",)
  ax2.hist(p_prof_mean, bins=bins_hist, color="#08519C", alpha=0.5, label="With profile",)
  ax2.set_xlabel("Scoring probability predicted by the model")
  ax2.set_ylabel("Number of shots")
  ax2.grid(alpha=0.3)

  plt.tight_layout()
  if results_path is not None:
    plt.savefig(results_path / "bayesian_calibration_curve.png")
  plt.show()

  return -999


def compare_shotQuality(trace_av, trace_prof, features_matrix, group, y_obs, sc_quality, three=None):
    """Our probability against SkillCorner's shotQuality, on the same shots: correlation, how well each
    one predicts the real makes, and both reliability curves. SkillCorner's model was trained on other
    data, ours on these shots."""
    from scipy.stats import pearsonr

    X_arr = np.asarray(features_matrix, dtype="float64")
    group_idx = np.asarray(group, dtype="int32").ravel()

    # Compute the probabilities for the average model
    post_avg = trace_av.posterior
    a_avg = post_avg["intercept"].values.reshape(-1)
    b_avg = post_avg["betas"].values.reshape(-1, X_arr.shape[1])
    eta_avg = a_avg[:, None] + b_avg @ X_arr.T
    ours_av = (1 / (1 + np.exp(-eta_avg))).mean(axis=0)

    # Compute the probabilities for the profile model
    post_prof = trace_prof.posterior
    n_groups = post_prof["alpha_group"].shape[-1]
    a_prof = post_prof["alpha_group"].values.reshape(-1, n_groups)
    b_prof = post_prof["betas_group"].values.reshape(-1, n_groups, X_arr.shape[1])
    eta_prof = a_prof[:, group_idx] + np.einsum("dsf,sf->ds", b_prof[:, group_idx, :], X_arr)
    ours_prof = (1 / (1 + np.exp(-eta_prof))).mean(axis=0)

    # SkillCorner shot quality and Shot outcome
    sc = np.asarray(sc_quality, float) / 100.0
    y = np.asarray(y_obs).ravel().astype(int)

    print(f"Pearson r2 (Average): {pearsonr(sc, ours_av)[0] ** 2:.3f}")
    print(f"Pearson r2 (Profile): {pearsonr(sc, ours_prof)[0] ** 2:.3f}")

    for name, p in (("Average", ours_av), ("Profile", ours_prof), ("SkillCorner shotQuality", sc)):
        print(f"{name:24s} AUC {roc_auc_score(y, p):.3f} | Brier {brier_score_loss(y, p):.4f} | Log Loss {log_loss(y, p):.4f} | "
              f"mean {p.mean():.3f} (real {y.mean():.3f})")

    # Comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    # ax1.scatter(sc * 100, ours_av * 100, s=8, alpha=0.4, facecolor = 'red', edgecolor = 'none') # preedictions for average player
    ax1.scatter(sc * 100, ours_prof * 100, s=8, alpha=0.4, facecolor='blue', edgecolor='k') # profile-based predictions

    ax1.plot([0, 100], [0, 100], "--", color="gray")

    ax1.set_xlabel("SkillCorner shotQuality (%)")
    ax1.set_ylabel("This model (%)")
    ax1.set_title(f"Same shots (r² = {pearsonr(sc, ours_av)[0] ** 2:.2f})")

    # Calibration curve
    for name, p, c in (("Average", ours_av, "red"), ("Profile", ours_prof, "blue"), ("SkillCorner shotQuality", sc, "green")):
        real, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax2.plot(pred * 100, real * 100, marker="o", lw=2, color=c, label=f"{name} (AUC {roc_auc_score(y, p):.3f} | Brier {brier_score_loss(y,p):.3f})", alpha = 0.8)
    ax2.plot([0, 100], [0, 100], "--", color="gray", label="Perfect calibration")
    ax2.set_xlabel("Predicted probability (%)")
    ax2.set_ylabel("Real make rate (%)")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(alpha=0.4, ls="--")
    plt.tight_layout()

    plt.savefig(results_path / 'skillcorner_comparison.png')
    print("Saved comparison with SkillCorner probabilities")
    plt.show()

def analyze_xpps_and_shot_making(trace_av, trace_prof, features_matrix, df_shots):
  """Decompose Points Per Shot (PPS) into Shot Quality, Role Effect, and Shot Making.

  Computes Expected Points Per Shot (xPPS = P(make) * shot_value) for both the
  complete-pooling baseline (Shot Quality) and the partial-pooling archetype model
  (xPPS_prof), comparing them against actual observed PPS across K-Means groups.

  Decomposition:
    Real PPS = Shot Quality (xPPS_avg) + Role Effect (xPPS_prof - xPPS_avg) + Shot Making Residual (Real - xPPS_prof)

  Interpretation:
    - Left panel (Shot Quality vs. Real PPS): Blue circles show actual group PPS;
      red diamonds show the profile-adjusted prediction. Vertical red segments
      illustrate how much the archetype model corrects the league-average baseline
      toward the observed truth.
    - Right panel (Value Decomposition): Blue bars isolate the structural efficiency
      gained/lost due to the shooter's tactical archetype (Role Effect), while
      orange bars capture unexplained variance/execution residuals (closer to 0
      indicates a well-calibrated archetype fit).
  """

  X_arr = np.asarray(features_matrix, dtype="float64")

  # Extract group indices, binary outcomes, and point values (2 or 3 points)
  group_idx = df_shots["profile"].astype(int).values
  outcome_num = df_shots["outcome"].astype(float).values
  shot_values = np.where(df_shots["is_three"].astype(bool), 3.0, 2.0)

  # Compute posterior mean make probabilities for the complete-pooling model (Shot Quality baseline)
  post_avg = trace_av.posterior
  a_avg = post_avg["intercept"].values.reshape(-1)
  b_avg = post_avg["betas"].values.reshape(-1, X_arr.shape[1])
  eta_avg = a_avg[:, None] + b_avg @ X_arr.T
  ours_av = (1 / (1 + np.exp(-eta_avg))).mean(axis=0)

  # Compute posterior mean make probabilities for the partial-pooling model (archetype-adjusted)
  post_prof = trace_prof.posterior
  n_groups = post_prof["alpha_group"].shape[-1]
  a_prof = post_prof["alpha_group"].values.reshape(-1, n_groups)
  b_prof = post_prof["betas_group"].values.reshape(-1, n_groups, X_arr.shape[1])
  eta_prof = a_prof[:, group_idx] + np.einsum("dsf,sf->ds", b_prof[:, group_idx, :], X_arr)
  ours_prof = (1 / (1 + np.exp(-eta_prof))).mean(axis=0)

  # Compute shot-level xPPS and aggregate metrics by K-Means tactical archetype
  df_eval = pd.DataFrame({
      "group": group_idx,
      "outcome": outcome_num,
      "xpps_avg": ours_av * shot_values,  # Shot Quality (pure context)
      "xpps_prof": ours_prof * shot_values,  # Profile-adjusted expectation
      "pps_real": outcome_num * shot_values,  # Real observed efficiency
  })

  summary = df_eval.groupby("group").agg(
          n_shots=("outcome", "count"),
          shot_quality=("xpps_avg", "mean"), # shot quality is the mean make probability of the average model
          xpps_profile=("xpps_prof", "mean"),
          real_pps=("pps_real", "mean"),).reset_index()

  # Decompose total PPS differential into tactical role impact vs. residual execution
  summary["role_effect"] = summary["xpps_profile"] - summary["shot_quality"] # how better (or worst) the profile performs compared to the average player for their selected shots (the higher, the better)
  summary["shot_making_res"] = summary["real_pps"] - summary["xpps_profile"] # how close is the xPPS profile prediction to the real scoring efficiency of the profile (closer to 0, better model fit; positive=overpeformance)

  # Compute shot-volume-weighted group error metrics (RMSE, MAE, and R-squared)
  w = summary["n_shots"] / summary["n_shots"].sum()
  rmse_avg = np.sqrt(np.sum(w * (summary["real_pps"] - summary["shot_quality"]) ** 2))
  rmse_prof = np.sqrt(np.sum(w * (summary["real_pps"] - summary["xpps_profile"]) ** 2))
  mae_avg = np.sum(w * np.abs(summary["real_pps"] - summary["shot_quality"]))
  mae_prof = np.sum(w * np.abs(summary["real_pps"] - summary["xpps_profile"]))

  pps_mean = np.sum(w * summary["real_pps"])
  ss_tot = np.sum(w * (summary["real_pps"] - pps_mean) ** 2)
  r2_avg = 1 - (rmse_avg**2 / ss_tot)
  r2_prof = 1 - (rmse_prof**2 / ss_tot)

  print("\n\n=== EVALUATION METRICS xPPS (Volume-weighted) ===")
  print(f"RMSE Average Model: {rmse_avg:.4f} PPS  |  R² among groups: {r2_avg:.3f}")
  print(f"RMSE Profile Model: {rmse_prof:.4f} PPS  |  R² among groups:"
      f" {r2_prof:.3f} (RMSE improvement: {rmse_avg - rmse_prof:+.4f})")
  print(f"MAE  Average Model: {mae_avg:.4f} PPS")
  print(f"MAE  Profile Model: {mae_prof:.4f} PPS  (MAE improvement: {mae_avg - mae_prof:+.4f})\n")
  print(summary[["group","n_shots","shot_quality", "xpps_profile",
          "real_pps","role_effect","shot_making_res",]].to_string(index=False))

  ## Visualize Shot Quality vs. Real PPS and value decomposition across archetypes
  fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)

  # Left subplot: Shot Quality (x-axis) vs. Real PPS & Archetype Prediction (y-axis)
  ax = axes[0]
  ax.scatter(summary["shot_quality"],summary["real_pps"],s=summary["n_shots"] * 1.,
      c="#1f77b4",alpha=0.85, edgecolors="black", label="Real observed PPS",zorder=3,) # real values

  # Plot 1:1 diagonal where Real PPS equals league-average Shot Quality
  lims = [min(summary["shot_quality"].min(), summary["real_pps"].min()) - 0.06,
      max(summary["shot_quality"].max(), summary["real_pps"].max()) + 0.06,]
  ax.plot(lims, lims,"--",color="gray",label="Real PPS = Shot Quality",zorder=2,)

  # Annotate each archetype cluster and draw vertical correction segments from baseline to profile prediction
  for _, row in summary.iterrows():
    name = CLUSTER_NAMES.get(int(row["group"]), f"Group {int(row['group'])}")
    ax.annotate(f"{name}\n(n={int(row['n_shots'])})", (row["shot_quality"], row["real_pps"]),
        textcoords="offset points",xytext=(0, 10),ha="center",fontsize=8,fontweight="bold",) # label with the number of shots per group
    ax.plot([row["shot_quality"], row["shot_quality"]], [row["shot_quality"], row["xpps_profile"]],
        color="#d62728",linewidth=2,alpha=0.8,zorder=2,) # vertical line showing the deviation from the model with respect to the shot quality 1:1 relation
    ax.scatter(row["shot_quality"],row["xpps_profile"],color="#d62728",marker="D",s=45,zorder=4,) # profile xPPs

  ax.scatter([],[],color="#d62728",marker="D",s=45,label="Profile prediction (xPPS_prof)",) # for the legend
  ax.set_xlim(lims)
  ax.set_ylim(lims)
  ax.set_xlabel("Shot Quality: xPPS Average Model (Points / Shot)")
  ax.set_ylabel("Real PPS (Points / Shot)")
  # ax.set_title("Shot Quality vs. Shot Making per Group")
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.legend(loc="upper left", fontsize=8.5)

  # Right subplot: Grouped bar chart decomposing Role Effect vs. Shot Making Residual
  ax2 = axes[1]
  x = np.arange(len(summary))
  width = 0.36
  ax2.bar(x - width / 2,summary["role_effect"],width,label="Profile over average (xPPS_prof - xPPS_avg)",color="#1f77b4")
  ax2.bar(x + width / 2,summary["shot_making_res"],width,label="Real over predicted (Real - xPPS_prof)",color="#ff7f0e",)
  ax2.axhline(0, color="black", linewidth=1)
  ax2.set_xticks(x)
  ax2.set_xticklabels([CLUSTER_NAMES.get(int(g), f"Group {int(g)}").replace(" · ", " ").replace(" ", "\n") for g in summary["group"]])
  ax2.set_ylabel("Points-per-shot differential (PPS)")
  # ax2.set_title("Decomposition: Tactical Role vs. Execution Residual")
  ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
  ax2.legend(fontsize=8.5)

  plt.tight_layout()
  plt.savefig(results_path / 'xPPs_evaluation.png')
  plt.show()
  return summary

def evaluate_global_uncertainty(trace_av, trace_prof, df_shots, X_arr):
  """Quantify shot-level and archetype-level posterior prediction uncertainty.

  Computes the Interquartile Range (IQR: P75 - P25) and the 94% Highest Density
  Interval (HDI) width across MCMC posterior draws for every shot, comparing the
  complete-pooling baseline against the hierarchical partial-pooling model.

  Interpretation:
    - Average vs. Profile Uncertainty: The Profile model naturally exhibits slightly
      wider credible intervals than the Average model because it estimates group-specific
      slopes from smaller per-archetype sample sizes (honest epistemic uncertainty).
    - Cross-Profile Differences: Archetypes with fewer shots or more heterogeneous
      shot selection show higher median and 90th-percentile HDI widths, signaling
      situations where partial pooling prevents overconfident point estimates.
  """
  group_idx = df_shots["profile"].astype(int).values
  outcome = df_shots["outcome"].astype(float).values

  # Extract posterior make probability draws for all shots: shape (n_draws, n_shots)
  post_avg = trace_av.posterior
  a_avg = post_avg["intercept"].values.reshape(-1)
  b_avg = post_avg["betas"].values.reshape(-1, X_arr.shape[1])
  p_avg_samples = 1.0 / (1.0 + np.exp(-(a_avg[:, None] + b_avg @ X_arr.T)))

  post_prof = trace_prof.posterior
  n_groups = post_prof["alpha_group"].shape[-1]
  a_prof = post_prof["alpha_group"].values.reshape(-1, n_groups)
  b_prof = post_prof["betas_group"].values.reshape(-1, n_groups, X_arr.shape[1])
  eta_prof = a_prof[:, group_idx] + np.einsum("dsf,sf->ds", b_prof[:, group_idx, :], X_arr)
  p_prof_samples = 1.0 / (1.0 + np.exp(-eta_prof))

  # Vectorized computation of IQR (P75 - P25) and 94% HDI width per shot
  iqr_avg = np.percentile(p_avg_samples, 75, axis=0) - np.percentile(p_avg_samples, 25, axis=0)
  iqr_prof = np.percentile(p_prof_samples, 75, axis=0) - np.percentile(p_prof_samples, 25, axis=0)

  # az.hdi along axis=0 returns lower and upper bounds with shape (n_shots, 2)
  hdi_avg = az.hdi(p_avg_samples, hdi_prob=0.94)
  hdi_prof = az.hdi(p_prof_samples, hdi_prob=0.94)
  hdi_width_avg = hdi_avg[:, 1] - hdi_avg[:, 0]
  hdi_width_prof = hdi_prof[:, 1] - hdi_prof[:, 0]

  # Aggregate shot-level uncertainty globally and by tactical archetype
  df_unc = pd.DataFrame({
      "group": group_idx,
      "iqr_avg": iqr_avg,
      "iqr_prof": iqr_prof,
      "hdi94_avg": hdi_width_avg,
      "hdi94_prof": hdi_width_prof,
  })

  print("=== GLOBAR UNCERTAINTY SUMMARY (Median among all shots) ===")
  print(f"Average Model -> IQR: {np.median(iqr_avg)*100:.2f}% | 94% HDI width: {np.median(hdi_width_avg)*100:.2f}%")
  print(f"Profile Model -> IQR: {np.median(iqr_prof)*100:.2f}% | 94% HDI width: {np.median(hdi_width_prof)*100:.2f}%\n")

  summary_group = (
      df_unc.groupby("group")
      .agg(
          n_shots=("iqr_prof", "count"),
          median_iqr_prof=("iqr_prof", lambda x: np.median(x) * 100),
          median_hdi94_prof=("hdi94_prof", lambda x: np.median(x) * 100),
          p90_hdi94_prof=("hdi94_prof", lambda x: np.percentile(x, 90) * 100),
      )
      .reset_index()
  )

  print("=== PROFILE UNCERTAINTY (%) ===")
  print(summary_group.to_string(index=False))
  return df_unc, summary_group