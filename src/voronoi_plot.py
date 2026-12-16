"""Plain Voronoi, Voronoi in time and time margin of one shot, at the release.

    python voronoi_plot.py                             # shot shot-191313-1-26
    python voronoi_plot.py --shot 845                  # or a row of models/all_shots_data.pkl, or another SkillCorner shot id

Three panels, same players:
  1. Plain Voronoi: everybody at the same speed, so each point goes to the closest player.
  2. Voronoi in time: each player at their own typical speed (as the model), so each point goes to the
     player who gets there first.
  3. Time margin T_def - T_att: blue where the attack arrives first, red where the defence does.
Uses the same functions as the model (features/time_voronoi.py). Drawn on a vertical half court, rim at the
bottom (court x upwards, court y to the left), as the in-game figure. Saves results/voronoi_<shot id>.png.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplbasketball import Court

from data_loader.skillcorner import load_game, match_dir
from features.kin import player_typical_speeds
from features.time_voronoi import (GRID_X, GRID_Y, MAX_MARGIN, X_MAX, X_MIN, Y_MAX, Y_MIN,
                                   team_time, time_to_reach)
from paths import MATCHES, MODELS, RESULTS
from utils import extract_shot_tracking_context

ATTACK, DEFENCE, SHOOTER = "#2166AC", "#B2182B", "#053061"
EXTENT = (-Y_MAX, -Y_MIN, X_MIN, X_MAX)  # vertical court: court x up, court y to the left

parser = argparse.ArgumentParser(description="Plain Voronoi, Voronoi in time and time margin of one shot")
parser.add_argument("--shot", default="shot-191313-1-26", help="SkillCorner shot id or row of the shot table (default: shot-191313-1-26)")
args = parser.parse_args()

# The shot
shots = pd.read_pickle(MODELS / "all_shots_data.pkl")
row = int(args.shot) if args.shot.isdigit() else int(np.flatnonzero(shots["id"] == args.shot)[0])
shot = shots.iloc[row]
shot_id = shot["id"]

# Typical speed of every player over the 10 games (as bayesian_shot.py)
games = {int(f.name): load_game(f) for f in sorted(MATCHES.iterdir()) if f.is_dir()}
speeds = player_typical_speeds(list(games.values()))

# Players at the release, the shooter first, attacking the rim at x < 0
ctx = extract_shot_tracking_context(games[int(shot["gameId"])], shot)
attackers, defenders = ctx["attackers_xy"], ctx["defenders_xy"]
players = np.vstack([attackers, defenders])
median = np.median(list(speeds.values()))
player_speeds = [speeds.get(pid, median) for pid in ctx["attacker_ids"] + ctx["defender_ids"]]
n_att = len(attackers)

# Step 1: time each player needs to reach every point, at one common speed and at their own speed
same_speed = np.array([time_to_reach(xy, 1.0) for xy in players])           # = distance
own_speed = np.array([time_to_reach(xy, s) for xy, s in zip(players, player_speeds)])

# Step 2: who gets to every point first
plain_owner = same_speed.argmin(axis=0)
time_owner = own_speed.argmin(axis=0)

# Step 3: which team gets there first, and by how much
margin = np.clip(team_time(defenders, player_speeds[n_att:]) - team_time(attackers, player_speeds[:n_att]),
                 -MAX_MARGIN, MAX_MARGIN)


def colour_cells(owner):
    """Light blue for attackers, light red for defenders, darker blue for the shooter's cell."""
    colours = np.array([plt.matplotlib.colors.to_rgba(c, 0.35) for c in [SHOOTER] + [ATTACK] * (n_att - 1)
                        + [DEFENCE] * len(defenders)])
    return colours[owner.T[:, ::-1]]  # turned to the vertical court


def draw_players(ax, show_speed=False):
    for k, (x, y) in enumerate(players):
        colour = SHOOTER if k == 0 else ATTACK if k < n_att else DEFENCE
        ax.scatter(-y, x, s=120 if k == 0 else 70, marker="*" if k == 0 else "o" if k < n_att else "s",
                   color=colour, edgecolor="white", linewidth=1.0, zorder=5)
        if show_speed:
            ax.text(-y, x + 1.3, f"{player_speeds[k]:.1f}", ha="center", fontsize=7, color=colour, zorder=6)


fig, axes = plt.subplots(1, 3, figsize=(16, 6), dpi=150)
court = Court(court_type="fiba", origin="center", units="ft")

panels = [
    ("Plain Voronoi\n(everybody at the same speed)", plain_owner, False),
    ("Voronoi in time\n(each player at their own speed, ft/s)", time_owner, True),
]
for ax, (title, owner, show_speed) in zip(axes[:2], panels):
    court.draw(ax=ax, orientation="vd")
    ax.imshow(colour_cells(owner), origin="lower", extent=EXTENT, interpolation="nearest", zorder=1)
    for k in range(len(players)):  # border of every player's cell
        ax.contour(-GRID_Y, GRID_X, (owner == k).astype(float), levels=[0.5], colors="#555555", linewidths=0.5, zorder=2)
    # frontier between the two teams (the margin = 0 line of the third panel, in the time Voronoi)
    ax.contour(-GRID_Y, GRID_X, (owner < n_att).astype(float), levels=[0.5], colors="#222222", linewidths=1.6, zorder=3)
    draw_players(ax, show_speed)
    ax.set_title(title, fontsize=11)

ax = axes[2]
court.draw(ax=ax, orientation="vd")
image = ax.imshow(margin.T[:, ::-1], origin="lower", extent=EXTENT, cmap="RdBu", vmin=-MAX_MARGIN, vmax=MAX_MARGIN,
                  alpha=0.8, zorder=1)
ax.contour(-GRID_Y, GRID_X, margin, levels=[0.0], colors="#222222", linewidths=1.0, zorder=2)
draw_players(ax)
ax.set_title("Time margin T_def - T_att", fontsize=11)
bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="Time difference (s)")
bar.ax.text(0.0, 1.02, "Attack\nreaches first", transform=bar.ax.transAxes, ha="left", va="bottom", fontsize=8, color=ATTACK)
bar.ax.text(0.0, -0.02, "Defence\nreaches first", transform=bar.ax.transAxes, ha="left", va="top", fontsize=8, color=DEFENCE)

for ax in axes:
    ax.set_xlim(-Y_MAX - 1, -Y_MIN + 1)
    ax.set_ylim(X_MIN - 1, X_MAX + 1)

fig.suptitle(f"{shot_id} | shooter (star)", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.95))
out = RESULTS / f"voronoi_{shot_id}.png"
plt.savefig(out)
print("Saved", out)
plt.show()
