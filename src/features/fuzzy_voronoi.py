"""Fuzzy Voronoi in time: the same arrival times as features/time_voronoi.py, but a point is not given to
the first player only. Every player gets a share of it, larger the sooner they arrive:

    share_i(x) = exp(-t_i(x) / tau) / sum over all players j of exp(-t_j(x) / tau)

The shares of a point add up to 1. A small tau gives back the time Voronoi (the first player takes it all);
a large tau shares the point more evenly, so the borders between players become blurred.
"""

import numpy as np

from features.time_voronoi import STEP, time_to_reach

TAU = 0.2  # s: a player arriving 0.2 s later gets e^-1 = 37 % of the weight of the first one


def shares(players_xy, speeds, tau=TAU):
    """Share of every point of the half court for each player, shape (players, ny, nx)."""
    # Step 1: when each player reaches every point
    times = np.array([time_to_reach(xy, s) for xy, s in zip(players_xy, speeds)])

    # Step 2: weight of each player, measured from the first one to arrive (always 1 for that one;
    # subtracting the minimum does not change the shares, it only avoids exp() of large numbers)
    weights = np.exp(-(times - times.min(axis=0)) / tau)

    # Step 3: divide by the total so the shares of each point add up to 1
    return weights / weights.sum(axis=0)


def fuzzy_voronoi(attackers_xy, defenders_xy, attacker_speeds, defender_speeds, tau=TAU):
    """Fuzzy partition of a shot. The shooter is the first attacker."""
    n_att = len(attackers_xy)
    s = shares(list(attackers_xy) + list(defenders_xy), list(attacker_speeds) + list(defender_speeds), tau)

    attack_share = s[:n_att].sum(axis=0)  # 1: only the attack, 0: only the defence, 0.5: contested
    return {
        "shares": s,
        "attack_share": attack_share,
        "shooter_area": float(s[0].sum() * STEP ** 2),  # sq ft, each point counted by the shooter's share
    }
