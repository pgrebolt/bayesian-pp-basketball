"""One real shot on the court at the release, with the chance of scoring given by the two Bayesian models.

    python ingame_prob_evaluation.py                       # shot shot-191313-1-26
    python ingame_prob_evaluation.py --shot 845            # or a row of models/all_shots_data.pkl, or another SkillCorner shot id

Saves results/ingame_<shot id>.png.
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import arviz as az
import joblib

from data_loader.skillcorner import match_dir, load_game, load_events, ground_truth
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mplbasketball import Court

from paths import MATCHES, MODELS, RESULTS
from groups import CLUSTER_NAMES

results_path = MODELS  # models and tables

## Shots data
SHOTS_FILE = MODELS / 'all_shots_data.pkl'
shots_df = pd.read_pickle(SHOTS_FILE)
parser = argparse.ArgumentParser(description='Chance of scoring of one shot, drawn on the court')
parser.add_argument('--shot', default='shot-191313-1-26', help='SkillCorner shot id or row of the shot table (default: shot-191313-1-26)')
args = parser.parse_args()
# row where shot appears
shot_number = int(args.shot) if args.shot.isdigit() else int(np.flatnonzero(shots_df['id'] == args.shot)[0])
shot_id = shots_df['id'].iloc[shot_number]  # SkillCorner shot id, used in the file name

shot_frame = shots_df['startFrame'].iloc[shot_number]
game_id = shots_df['gameId'].iloc[shot_number].astype(str)
shooter_id = shots_df['shooterId'].iloc[shot_number].astype(str)
is_three = shots_df['is_three'].iloc[shot_number].astype(bool)

print("Number of available shots: ", shots_df.shape[0])
print("List of available shot data: ")
print(list(shots_df.columns))

#### Evaluate shot probability and IQR
def compute_shot_prob(shot_idx, use_profile=True):
    # Load features scaler
    scaler = joblib.load(MODELS / 'features_scaler.pkl')

    # Load trace from Bayesian models
    average = az.from_netcdf(results_path / "bayesian_shot_average.nc")
    print("Loaded average player model")
    profile = az.from_netcdf(results_path / "bayesian_shot_kmeans.nc")
    print("Loaded profile model")

    # Extract the features used in the Bayesian model
    beta_dims = average.posterior["betas"].dims
    feature_dim = beta_dims[-1]  # The last dimension corresponds to the features
    feature_cols = list(average.posterior.coords[feature_dim].values) # in the same order as trained!
    print("Model features:", feature_cols)

    # Define features of the shot
    shot_row = shots_df.iloc[shot_idx]
    x_raw = shot_row[feature_cols].values.astype(float).reshape(1, -1)
    x_vec = scaler.transform(x_raw).reshape(-1)

    if use_profile == True: # Take into account the player profile
        # Extract player cluster
        agg = pd.read_csv(results_path / "player_aggregates_clustered.csv")
        group_idx = agg['cluster'][agg['player_id'].astype(str) == shooter_id]
        # print("Shooter group: ", CLUSTER_NAMES[group_idx.astype(int)])

        # group_idx = int(shot_row["group"])
        n_groups = profile.posterior["alpha_group"].shape[-1]
        a = profile.posterior["alpha_group"].values.reshape(-1, n_groups)[:, group_idx]
        b = profile.posterior["betas_group"].values.reshape(-1, n_groups, len(feature_cols))[:, group_idx, :]
        eta = a + b @ x_vec

    else: # Average player scoring probability
        a = average.posterior["intercept"].values.reshape(-1)
        b = average.posterior["betas"].values.reshape(-1, len(feature_cols))
        eta = a + b @ x_vec

    p_samples = 1.0 / (1.0 + np.exp(-eta))

    hdi_bounds = az.hdi(p_samples, hdi_prob=0.94) if use_profile==False else az.hdi(p_samples, hdi_prob=0.94)[0]

    return {
        "median": float(np.median(p_samples)),
        "hdi_low": float(hdi_bounds[0]),
        "hdi_high": float(hdi_bounds[1]),
        'quantile25' : float(np.percentile(p_samples, 25)),
        'quantile75' : float(np.percentile(p_samples, 75))
    }

prob_avg = compute_shot_prob(shot_number, use_profile=False)
prob_prof = compute_shot_prob(shot_number, use_profile=True)

print("Average:", prob_avg)
print("Profile:", prob_prof)


# Folder path to the match data: dynamic events, game data and tracking data
root = MATCHES          # folder that contains subfolders like "114243"
folder = match_dir(root, game_id)       # -> Path("/path/to/matches/114243")

# Define the basketball court geometry (FIBA standard, origin at center court, units in feet)
court = Court(court_type='fiba', origin='center',
              units='ft')  # could be taken from game.court (there are naming incompatibilities)


team_colors = {'home': '#FF0000', 'away': '#0000FF'}  # example team colors for home and away teams

#####################################################################
###################### Match tracking data ##########################
#####################################################################

# load tracking / roster into a Game object
game = load_game(folder)
print("#"*80)
print("#"*30, "Game tracking data", "#"*30)
print("#"*80)
print("Available game data:", game.__dict__.keys())
print("frames:", len(game.frames), "players rows:", len(game.players))
print("Loaded game:", game.game_id)
print("Home team:", game.home_team_id, "      Away team:", game.away_team_id)
print("Home team name:", game.team_names[game.home_team_id], "      Away team name:", game.team_names[game.away_team_id])
print("Team roster data:", game.roster.columns)
print("#"*50)
print("Available frame data:", game.frames.columns)   # first frame info
print("#"*50)
print("Available on-court players data:", game.players.columns)  # first frame player positions
print("#"*80, '\n')

######## Plot court in-shot situation #######

fig, ax = court.draw(showaxis=False, orientation="vd")

# Game time information
period = game.frames['period'][game.frames['frame_idx'] == shot_frame].values[0]
shot_clock = game.frames['shot_clock'][game.frames['frame_idx'] == shot_frame].values[0]
game_clock = game.frames['game_clock'][game.frames['frame_idx'] == shot_frame].values[0]
game_clock_min = int(game_clock // 60)
game_clock_sec = int(game_clock % 60)

team_ids = game.players['team_id'].unique()
frame_players_all = game.players[game.players["frame_idx"] == shot_frame]

shooter_mask = frame_players_all['player_id'] == shooter_id
shooter_x = frame_players_all.loc[shooter_mask, 'x'].iloc[0]
shooter_coords_positive = shooter_x < 0

for team_id in team_ids:

    team_players = frame_players_all[frame_players_all['team_id'] == team_id]  # access only the players of a team on court

    # Pick first frame positions
    # COORDINATE SIGNS NEED TO BE CHANGED IN AGREEMENT WITH court.draw() ORIENTATION
    if shooter_coords_positive:
        players_x = team_players[team_players['frame_idx'] == shot_frame]['y']
        players_y = team_players[team_players['frame_idx'] == shot_frame]['x']
        ball_x = game.frames[game.frames['frame_idx'] == shot_frame]['ball_y']
        ball_y = game.frames[game.frames['frame_idx'] == shot_frame]['ball_x']
        ball_z = game.frames[game.frames['frame_idx'] == shot_frame]['ball_z']
    else:
        players_x = team_players[team_players['frame_idx'] == shot_frame]['y']
        players_y = - team_players[team_players['frame_idx'] == shot_frame]['x']
        ball_x = game.frames[game.frames['frame_idx'] == shot_frame]['ball_y']
        ball_y = - game.frames[game.frames['frame_idx'] == shot_frame]['ball_x']
        ball_z = game.frames[game.frames['frame_idx'] == shot_frame]['ball_z']

    # Plot the players on the court
    if team_id == team_ids[0]:
        scat1 = ax.scatter(players_x, players_y, edgecolor=team_colors['home'], facecolor='none', s=50, alpha=0.5)
    elif team_id == team_ids[1]:
        scat2 = ax.scatter(players_x, players_y, edgecolor=team_colors['away'], facecolor='none', s=50, alpha=0.5)

    # Draw shooter marker (combination is circle and cross)
    shooter_mask = team_players['player_id'].astype(str) == shooter_id
    shooter_team_id = game.players['team_id'][game.players['player_id'].astype(str) == shooter_id].iloc[0] # ID of the shooter's team (to match colors)
    ha_key = 'home' if team_id == team_ids[0] else 'away'
    ax.scatter(players_x[shooter_mask], players_y[shooter_mask], color=team_colors[ha_key], marker='x', s=50, alpha=0.5)


    # Plot players jerseys
    #for player in team_players['player_id'].unique():
    #    player_pos = team_players[(team_players['player_id'] == player) & (team_players['frame_idx'] == 0)]
    #    if not player_pos.empty:
    #        ax.text(player_pos['x'].values[0], player_pos['y'].values[0],
    #                game.roster[game.roster['player_id'] == player]['jersey'].values[0],
    #                color='black', fontsize=8, ha='center', va='center')


# Draw the  ball position
scat_ball = ax.scatter(ball_x, ball_y, label="Ball", s=20, c='orange', alpha=0.8, zorder=2)

# Add shot outcome probability
shooter_name = game.roster.loc[game.roster["player_id"].astype(str) == str(shooter_id), "name"].values
agg = pd.read_csv(results_path / "player_aggregates_clustered.csv")
shooter_group = agg['cluster'][agg['player_id'].astype(str) == shooter_id]
shooter_label = shooter_name[0] if len(shooter_name) > 0 else f"ID {shooter_id}"
cluster_label = CLUSTER_NAMES.get(int(shooter_group.iloc[0]), f"Profile {shooter_group}")
shot_pts = 3 if is_three else 2
xpps_val = prob_prof["median"] * shot_pts

info_text = (
    f"Shooter: {shooter_label}\n"
    f"Role: {cluster_label}\n"
    "──────────────────────────\n"
    f"P(make): {prob_prof['median']*100:.1f}%  [IQR:"
    f" {prob_prof['quantile25']*100:.1f}%–{prob_prof['quantile75']*100:.1f}%]\n"
    f"Avg Player: {prob_avg['median']*100:.1f}%  |  xPPS: {xpps_val:.2f}"
)

ax.text(49.21 / 2 - 1.0,-1.0,info_text,ha="right",va="top",fontsize=8.5,family="monospace",
    bbox=dict(boxstyle="round,pad=0.5",edgecolor="#334155",facecolor="#f8fafc",
        alpha=0.95,), zorder=7,)

### Title with game information
ax.set_title(
    f"Period: {period} - Game clock: {game_clock_min}:{game_clock_sec} - Shot clock: {shot_clock:.2f}\n"
    f"{game.team_names[game.home_team_id]} vs {game.team_names[game.away_team_id]}")

plt.tight_layout()
plt.savefig(RESULTS / f'ingame_{shot_id}.png')
print('Saved', RESULTS / f'ingame_{shot_id}.png')
# plt.show()



