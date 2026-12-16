"""Tracking around a shot: positions, trajectories and velocities of the ten players at the release."""


def extract_shot_tracking_context(game, shot, kin_window: int = 10, fps: float = 25.0, post_window: int = 10):
    """Extract and normalise the coordinates of attackers, defenders and the shot trajectories.

    Trajectories cover frames [startFrame - kin_window, startFrame + post_window]; ``*_traj_t``
    holds the time of each row in seconds relative to the release (0 = release frame), taken
    from the real frame indices so missing frames are handled.
    """
    import numpy as np
    import pandas as pd

    sf = int(shot["startFrame"])
    sid = str(shot["shooterId"])
    off_team = str(shot["offTeamId"])
    def_team = str(shot["defTeamId"])

    fp = game.players[game.players["frame_idx"].values == sf]
    if len(fp) < 10 or sid not in fp["player_id"].values:
        return None

    off_p = fp[fp["team_id"] == off_team]
    def_p = fp[fp["team_id"] == def_team]
    if len(off_p) != 5 or len(def_p) != 5:
        return None

    sh_row = off_p[off_p["player_id"] == sid]
    other_off = off_p[off_p["player_id"] != sid]
    ordered_off = pd.concat([sh_row, other_off], ignore_index=True)

    off_xy = ordered_off[["x", "y"]].to_numpy(dtype=float)
    def_xy = def_p[["x", "y"]].to_numpy(dtype=float)

    # The offense attacks the hoop at negative x after normalisation (as in the event tables).
    flip = off_xy[0, 0] > 0
    if flip:
        off_xy = -off_xy
        def_xy = -def_xy

    hist_frames = np.arange(sf - kin_window, sf + post_window + 1)
    hist_df = game.players[np.isin(game.players["frame_idx"].values, hist_frames)]

    def trajectory(player_id):
        rows = hist_df[hist_df["player_id"] == player_id].sort_values("frame_idx")
        if len(rows) < 4 or sf not in rows["frame_idx"].values:
            return None, None
        xy = rows[["x", "y"]].to_numpy(dtype=float)
        return (-xy if flip else xy), (rows["frame_idx"].to_numpy() - sf) / float(fps)

    sh_traj, sh_t = trajectory(sid)

    dists = np.hypot(def_xy[:, 0] - off_xy[0, 0], def_xy[:, 1] - off_xy[0, 1])
    c_idx = int(np.argmin(dists))
    c_def_id = str(def_p.iloc[c_idx]["player_id"])
    def_traj, def_t = trajectory(c_def_id)

    # Velocity (ft/s) of every player at the release, same order as attackers_xy then defenders_xy
    from features.kin import taylor_expansion
    velocities = np.zeros((10, 2))
    for k, pid in enumerate(ordered_off["player_id"].tolist() + def_p["player_id"].tolist()):
        traj, t = trajectory(pid)
        if traj is not None:
            kin = taylor_expansion(traj, t=t)
            velocities[k] = kin["vx"], kin["vy"]

    # Ball at the release (NaN when not tracked), same orientation as the players
    ball = game.frames.loc[game.frames["frame_idx"].values == sf, ["ball_x", "ball_y"]].to_numpy(dtype=float)
    ball_xy = (-ball[0] if flip else ball[0]) if len(ball) else np.full(2, np.nan)

    rim_normalized = np.array([-40.8, 0.0])
    dist_to_rim = float(np.hypot(rim_normalized[0] - off_xy[0, 0], rim_normalized[1] - off_xy[0, 1]))

    return {
        "attackers_xy": off_xy,
        "defenders_xy": def_xy,
        "attacker_ids": ordered_off["player_id"].astype(str).tolist(),
        "defender_ids": def_p["player_id"].astype(str).tolist(),
        "velocities": velocities,
        "ball_xy": ball_xy,
        "shooter_traj": sh_traj,
        "shooter_traj_t": sh_t,
        "defender_traj": def_traj,
        "defender_traj_t": def_t,
        "closest_def_idx": c_idx,
        "closest_def_dist": float(dists[c_idx]),
        "shooter_id": sid,
        "is_three": int(bool(shot.get("three", False))),
        "shot_distance": float(shot.get("distance", dist_to_rim)),
        "shot_clock": float(shot.get("shotClock", 12.0)) if pd.notnull(shot.get("shotClock")) else 12.0,
    }
