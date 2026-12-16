"""Voronoi in time, after squared2020 (2017), "Voronoi tessellation and rebounding position: defining
distance by seconds".

Each player runs straight to a point at their own fixed speed, so the time they need is

    t_i(x) = ||x - p_i|| / s_i

A team reaches a point when its first player gets there:

    T_att(x) = min over attackers of t_i(x)        T_def(x) = min over defenders of t_j(x)

and the difference tells which team wins each point (s; > 0: the attack gets there first):

    margin(x) = T_def(x) - T_att(x)

Coordinates are in feet, normalised so the attack goes to the rim at (-40.8, 0).
"""

import numpy as np

from utils import extract_shot_tracking_context

RIM = np.array([-40.8, 0.0])

# Half court cut into 0.5 ft squares; each square is represented by its centre
STEP = 0.5
X_MIN, X_MAX = -45.93, 0.0
Y_MIN, Y_MAX = -24.605, 24.605
GRID_X, GRID_Y = np.meshgrid(np.arange(X_MIN + STEP / 2, X_MAX, STEP),
                             np.arange(Y_MIN + STEP / 2, Y_MAX, STEP))

PAINT_X_MAX, PAINT_HALF_WIDTH = -26.93, 8.05
CORRIDOR_HALF_WIDTH = 3.0  # ft on each side of the shooter-rim line
MAX_MARGIN = 2.0           # a point won by more than 2 s counts as 2 s
DEFAULT_SPEED = 17.8       # ft/s for everybody when no speeds are given (as the previous FVoronoi)


def time_to_reach(player_xy, speed):
    """Seconds one player needs to reach every point of the half court."""
    distance = np.hypot(GRID_X - player_xy[0], GRID_Y - player_xy[1])
    return distance / speed


def team_time(players_xy, speeds):
    """Seconds a team needs to reach every point: the time of its first player to arrive."""
    times = [time_to_reach(xy, s) for xy, s in zip(players_xy, speeds)]
    return np.min(times, axis=0)


def time_voronoi(attackers_xy, defenders_xy, attacker_speeds, defender_speeds):
    """The four time-Voronoi features of a shot. The shooter is the first attacker."""
    shooter = attackers_xy[0]

    # Step 1: when each team reaches every point
    t_att = team_time(attackers_xy, attacker_speeds)
    t_def = team_time(defenders_xy, defender_speeds)

    # Step 2: which team arrives first, and by how much
    margin = np.clip(t_def - t_att, -MAX_MARGIN, MAX_MARGIN)

    # Step 3: read the maps
    # Shooter area: points the shooter reaches before anybody else (teammates included)
    t_shooter = time_to_reach(shooter, attacker_speeds[0])
    t_others = team_time(list(attackers_xy[1:]) + list(defenders_xy),
                         list(attacker_speeds[1:]) + list(defender_speeds))
    shooter_area = np.sum(t_shooter < t_others) * STEP ** 2

    # Time the closest defender (in time) needs to reach the shooter
    def_time_to_shooter = min(np.hypot(*(d - shooter)) / s for d, s in zip(defenders_xy, defender_speeds))

    # Mean margin in the paint
    paint = (GRID_X <= PAINT_X_MAX) & (np.abs(GRID_Y) <= PAINT_HALF_WIDTH)
    paint_margin = margin[paint].mean()

    # Mean margin in the corridor from the shooter to the rim
    to_rim = RIM - shooter
    rim_distance = np.hypot(*to_rim)
    direction = to_rim / rim_distance
    along = (GRID_X - shooter[0]) * direction[0] + (GRID_Y - shooter[1]) * direction[1]
    across = (GRID_X - shooter[0]) * direction[1] - (GRID_Y - shooter[1]) * direction[0]
    corridor = (along >= 0) & (along <= rim_distance) & (np.abs(across) <= CORRIDOR_HALF_WIDTH)
    corridor_margin = margin[corridor].mean() if corridor.any() else 0.0

    return {
        "shooter_voronoi_area": round(float(shooter_area), 3),
        "def_time_to_shooter": round(float(def_time_to_shooter), 4),
        "corridor_time_margin": round(float(corridor_margin), 4),
        "paint_time_margin": round(float(paint_margin), 4),
    }


def shot_angles(attackers_xy, defenders_xy):
    """Where the shooter is seen from the rim, and where the closest defender stands."""
    shooter = attackers_xy[0]

    # 0 deg: in the corner, along the baseline; 90 deg: straight in front of the rim
    shot_angle_baseline = np.degrees(np.arctan2(shooter[0] - RIM[0], abs(shooter[1])))

    # +90 deg: closest defender between shooter and rim; 0: beside; -90: behind
    to_defenders = defenders_xy - shooter
    closest = to_defenders[np.argmin(np.hypot(to_defenders[:, 0], to_defenders[:, 1]))]
    to_rim = RIM - shooter
    cos = closest @ to_rim / (np.hypot(*closest) * np.hypot(*to_rim))
    closest_def_angle = np.degrees(np.arcsin(np.clip(cos, -1.0, 1.0)))

    return {"shot_angle_baseline": round(float(shot_angle_baseline), 2),
            "closest_def_angle": round(float(closest_def_angle), 2)}


def shot_voronoi_features(game, shot, speeds):
    """Time-Voronoi features and angles of a shot, from the tracking at the release.

    speeds: {player_id: speed in ft/s}. A player not in it gets the median speed; with no speeds
    (None), everybody gets DEFAULT_SPEED.
    """
    ctx = extract_shot_tracking_context(game, shot)
    if ctx is None:
        raise ValueError("No 5v5 tracking at the release of this shot.")
    attackers, defenders = ctx["attackers_xy"], ctx["defenders_xy"]

    speeds = speeds or {}
    median = np.median(list(speeds.values())) if speeds else DEFAULT_SPEED
    attacker_speeds = [speeds.get(pid, median) for pid in ctx["attacker_ids"]]
    defender_speeds = [speeds.get(pid, median) for pid in ctx["defender_ids"]]

    return {**time_voronoi(attackers, defenders, attacker_speeds, defender_speeds),
            **shot_angles(attackers, defenders)}
