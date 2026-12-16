"""Kinematics module: 3rd-order Taylor expansion for player tracking coordinates.

=============================================================================
MATHEMATICAL FORMULAS FOR KINEMATIC METRICS
=============================================================================
Given a 2D trajectory p(tau) sampled at times tau_k around the release (tau = 0),
a least-squares Taylor polynomial (local polynomial / Savitzky-Golay fit):
  p(tau) = c0 + c1*tau + c2*tau^2 + c3*tau^3
The tracking runs at 25 fps (dt = 0.04 s). The window is centred on the release
(10 frames before and after by default): derivatives evaluated at the edge of a
one-sided window amplify the tracking noise, mostly for the acceleration and jerk.

1. Smoothed Position at release:
   p(0) = c0 = (c0_x, c0_y)

2. Velocity & Speed at release (1st derivative):
   v(0) = dp/dtau|_{tau=0} = c1 = (c1_x, c1_y)
   speed = ||v|| = sqrt(vx^2 + vy^2)

3. Acceleration at release (2nd derivative):
   a(0) = d^2p/dtau^2|_{tau=0} = 2*c2 = (2*c2_x, 2*c2_y)
   accel = ||a|| = 2 * sqrt(c2_x^2 + c2_y^2)

4. Jerk at release (3rd derivative, abrupt stop / deceleration):
   j(0) = d^3p/dtau^3|_{tau=0} = 6*c3 = (6*c3_x, 6*c3_y)
   jerk = ||j|| = 6 * sqrt(c3_x^2 + c3_y^2)

5. Velocity Towards Rim & Heading Alignment:
   u_rim = (p_rim - p_shooter) / ||p_rim - p_shooter||
   v_towards_rim = dot(v_shooter, u_rim)
   heading_align = v_towards_rim / (||v_shooter|| + 1e-5)  in [-1.0, 1.0]

6. Defender Closing Speed & Acceleration:
   u_close = (p_shooter - p_defender) / ||p_shooter - p_defender||
   closing_speed = dot(v_defender - v_shooter, u_close)   (> 0: the gap is shrinking)
   closing_accel = dot(a_defender, u_close)
=============================================================================
"""

from typing import Optional, Dict, Any
import numpy as np


def _zero_kinematics(x: float, y: float, n: int, time_span: float) -> dict:
    return {
        "x": float(x), "y": float(y),
        "vx": 0.0, "vy": 0.0, "speed": 0.0,
        "ax": 0.0, "ay": 0.0, "accel": 0.0,
        "jx": 0.0, "jy": 0.0, "jerk": 0.0,
        "n_frames": n, "time_span": round(time_span, 4),
    }


def taylor_expansion(xy, fps: float = 25.0, t=None, order: int = 3, eval_time: float = 0.0) -> dict:
    """Compute position, velocity, acceleration, and jerk via a least-squares Taylor expansion.

    Parameters
    ----------
    xy : array-like of shape (N, 2)
        Sequence of [x, y] coordinates around the instant of interest.
    fps : float
        Sampling frequency in Hz (SkillCorner tracking: 25 Hz -> dt = 0.04 s).
        Only used when ``t`` is not given.
    t : array-like of shape (N,), optional
        Time of each sample in seconds. Defaults to consecutive frames ending at 0,
        i.e. the last point is the instant of interest.
    order : int
        Polynomial order (3 -> up to jerk). Lowered automatically so that the fit
        always has more points than coefficients.
    eval_time : float
        Time (s) at which the derivatives are evaluated.

    Returns
    -------
    dict with:
      - 'x', 'y': smoothed position (ft)
      - 'vx', 'vy': velocity components (ft/s)
      - 'speed': scalar speed ||v|| (ft/s)
      - 'ax', 'ay': acceleration components (ft/s^2)
      - 'accel': scalar acceleration magnitude ||a|| (ft/s^2)
      - 'jx', 'jy': jerk components (ft/s^3)
      - 'jerk': scalar jerk magnitude ||j|| (ft/s^3)
      - 'n_frames': length of the input trajectory
      - 'time_span': duration of the window in seconds
    """
    coords = np.asarray(xy, dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape(-1, 2)

    n = len(coords)
    if t is None:
        t = np.arange(-(n - 1), 1) / float(fps)
    tau = np.asarray(t, dtype=float) - float(eval_time)
    time_span = float(tau.max() - tau.min()) if n > 1 else 0.0

    if n < 2:
        return _zero_kinematics(coords[0, 0], coords[0, 1], n, time_span)

    # At least one more point than coefficients: an exact interpolation would pass all the noise through
    deg = int(min(order, n - 2)) if n > 2 else 1

    # Fit p(tau) = sum_k c_k tau^k on a rescaled time axis for a well conditioned system
    scale = max(float(np.abs(tau).max()), 1e-9)
    V = np.vander(tau / scale, deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(V, coords, rcond=None)
    coef = coef / (scale ** np.arange(deg + 1))[:, None]
    coef = np.vstack([coef, np.zeros((max(0, 4 - len(coef)), 2))])

    # Derivatives at tau = 0
    vx, vy = coef[1]
    ax, ay = 2.0 * coef[2]
    jx, jy = 6.0 * coef[3]

    return {
        "x": float(coef[0, 0]),
        "y": float(coef[0, 1]),
        "vx": float(vx),
        "vy": float(vy),
        "speed": float(np.hypot(vx, vy)),
        "ax": float(ax),
        "ay": float(ay),
        "accel": float(np.hypot(ax, ay)),
        "jx": float(jx),
        "jy": float(jy),
        "jerk": float(np.hypot(jx, jy)),
        "n_frames": n,
        "time_span": round(time_span, 4),
    }


def player_top_speeds(games, quantile: float = 0.99, min_frames: int = 2000) -> dict:
    """Top speed of each player (ft/s): a high quantile of SkillCorner's speed over the live,
    detected frames of the given games, pooled. Players with fewer frames are left out."""
    import pandas as pd

    speeds = []
    for game in games:
        live = game.frames["frame_idx"][game.frames["live"]]
        rows = game.players[game.players["frame_idx"].isin(live) & (game.players["is_detected"] == 1)]
        speeds.append(rows[["player_id", "speed"]])
    speeds = pd.concat(speeds).dropna()
    stats = speeds.groupby("player_id")["speed"].agg(["size", lambda x: x.quantile(quantile)])
    stats.columns = ["n", "top"]
    return stats.loc[stats["n"] >= min_frames, "top"].to_dict()


def ball_arrival_angles(game, shot, window_s: float = 3.0, catch_radius: float = 3.0) -> dict:
    """Where the ball came from when the shooter caught it, before the shot.

    Going back from the release, the catch is the first frame after the ball was last more than
    ``catch_radius`` ft from the shooter (within ``window_s`` seconds). From the ball just before it:
      ball_angle_xy: 90 - angle(shooter->ball, shooter->rim) (deg; +90: from the rim side, e.g. a
                     kick-out from the paint; 0: from the side; -90: from behind the shooter)
      ball_angle_z:  slope of the ball's last 4 frames before the catch (deg; > 0 rising, e.g. a bounce
                     pass; < 0 dropping, e.g. a lob)
    NaN when the ball did not leave the shooter in the window (e.g. a long dribble).
    """
    nan = {"ball_angle_xy": np.nan, "ball_angle_z": np.nan}
    sf, sid = int(shot["startFrame"]), str(shot["shooterId"])
    frames = np.arange(sf - int(window_s * game.fps), sf + 1)
    players = game.players[np.isin(game.players["frame_idx"].values, frames) & (game.players["player_id"].values == sid)]
    ball = game.frames[np.isin(game.frames["frame_idx"].values, frames)]
    track = players.set_index("frame_idx")[["x", "y"]].join(ball.set_index("frame_idx")[["ball_x", "ball_y", "ball_z"]], how="inner")
    if sf not in track.index or len(track) < 10:
        return nan
    away = np.hypot(track["ball_x"] - track["x"], track["ball_y"] - track["y"]).to_numpy() > catch_radius
    if not away.any():
        return nan
    last_away = int(np.flatnonzero(away)[-1])
    if last_away >= len(track) - 1 or last_away < 4:
        return nan
    before, catch = track.iloc[last_away], track.iloc[last_away + 1]
    release = track.loc[sf]
    rim = np.array([-40.8, 0.0]) * (-1.0 if release["x"] > 0 else 1.0)  # same hoop as the shot, in raw coordinates
    to_ball = np.array([before["ball_x"] - catch["x"], before["ball_y"] - catch["y"]])
    to_rim = rim - np.array([release["x"], release["y"]])
    cos = to_ball @ to_rim / max(np.hypot(*to_ball) * np.hypot(*to_rim), 1e-9)
    approach = track.iloc[last_away - 3: last_away + 1]
    rise = approach["ball_z"].iloc[-1] - approach["ball_z"].iloc[0]
    run = np.hypot(np.diff(approach["ball_x"]), np.diff(approach["ball_y"])).sum()
    return {"ball_angle_xy": round(float(np.degrees(np.arcsin(np.clip(cos, -1.0, 1.0)))), 2),
            "ball_angle_z": round(float(np.degrees(np.arctan2(rise, max(run, 1e-6)))), 2)}


def closing_kinematics(pos_target, pos_pursuer, vel_pursuer) -> dict:
    """Compute relative distance and closeout rate toward a target."""
    diff = np.asarray(pos_target, dtype=float) - np.asarray(pos_pursuer, dtype=float)
    dist = float(np.hypot(diff[0], diff[1]))
    if dist < 1e-6:
        return {"distance": 0.0, "closing_speed": 0.0}

    unit_vec = diff / dist
    closing_speed = float(np.dot(vel_pursuer, unit_vec))
    return {"distance": dist, "closing_speed": closing_speed}


class Kinematics:
    """Compute and store the kinematic variables of the shooter and the defender."""

    def __init__(
        self,
        shooter_traj: Any = None,
        defender_traj: Optional[np.ndarray] = None,
        rim_xy: np.ndarray = np.array([-40.8, 0.0]),
        fps: float = 25.0,
        game: Any = None,
        shot: Any = None,
        shooter_t: Optional[np.ndarray] = None,
        defender_t: Optional[np.ndarray] = None,
        order: int = 3,
    ):
        self.fps = float(fps)
        self.rim_xy = np.asarray(rim_xy, dtype=float)
        self.ball_angles = {"ball_angle_xy": np.nan, "ball_angle_z": np.nan}

        # Allow Kinematics(game, shot) directly!
        if hasattr(shooter_traj, "players") and (defender_traj is not None or shot is not None):
            g = shooter_traj
            s = defender_traj if defender_traj is not None else shot
            self.fps = float(getattr(g, "fps", self.fps))
            from utils import extract_shot_tracking_context
            ctx = extract_shot_tracking_context(g, s, fps=self.fps)
            self.ball_angles = ball_arrival_angles(g, s)
            shooter_traj = defender_traj = None
            if ctx is not None:
                shooter_traj, shooter_t = ctx["shooter_traj"], ctx["shooter_traj_t"]
                defender_traj, defender_t = ctx["defender_traj"], ctx["defender_traj_t"]

        # Shooter kinematics (at the instant of release, t = 0)
        if shooter_traj is not None and len(shooter_traj) >= 4:
            self.sh_kin = taylor_expansion(shooter_traj, fps=self.fps, t=shooter_t, order=order)
        else:
            self.sh_kin = {"vx": 0.0, "vy": 0.0, "speed": 0.0, "ax": 0.0, "ay": 0.0, "accel": 0.0, "jx": 0.0, "jy": 0.0, "jerk": 0.0}

        p_sh = self._position_at_release(shooter_traj, shooter_t)

        # Velocity towards the rim and alignment
        if p_sh is not None:
            to_rim = self.rim_xy - p_sh
            d_rim = float(np.hypot(to_rim[0], to_rim[1]))
            if d_rim > 1e-4:
                u_rim = to_rim / d_rim
                self.v_towards_rim = float(np.dot([self.sh_kin["vx"], self.sh_kin["vy"]], u_rim))
                self.heading_align = float(self.v_towards_rim / self.sh_kin["speed"]) if self.sh_kin["speed"] > 0.1 else 0.0
            else:
                self.v_towards_rim, self.heading_align = 0.0, 0.0
        else:
            self.v_towards_rim, self.heading_align = 0.0, 0.0

        # Kinematics of the closest defender
        p_def = self._position_at_release(defender_traj, defender_t)
        if defender_traj is not None and len(defender_traj) >= 4 and p_sh is not None and p_def is not None:
            self.def_kin = taylor_expansion(defender_traj, fps=self.fps, t=defender_t, order=order)
            rel_vel = np.array([self.def_kin["vx"] - self.sh_kin["vx"], self.def_kin["vy"] - self.sh_kin["vy"]])
            close = closing_kinematics(p_sh, p_def, rel_vel)
            self.closing_speed = close["closing_speed"]
        else:
            self.def_kin = {"speed": 0.0, "accel": 0.0, "jerk": 0.0, "vx": 0.0, "vy": 0.0}
            self.closing_speed = 0.0

    @staticmethod
    def _position_at_release(traj, t) -> Optional[np.ndarray]:
        """Raw position at t = 0 (or the last sample when no times are given)."""
        if traj is None or len(traj) == 0:
            return None
        traj = np.asarray(traj, dtype=float)
        if t is None:
            return traj[-1]
        return traj[int(np.argmin(np.abs(np.asarray(t, dtype=float))))]

    def get_features(self) -> dict:
        """Return the subvector of kinematic variables for the model."""
        return {
            "shooter_speed": round(self.sh_kin["speed"], 2),
            "shooter_accel": round(self.sh_kin["accel"], 2),
            "shooter_jerk": round(self.sh_kin["jerk"], 2),
            "shooter_v_towards_rim": round(self.v_towards_rim, 2),
            "shooter_heading_align": round(self.heading_align, 3),
            "closest_def_speed": round(self.def_kin["speed"], 2),
            "closest_def_accel": round(self.def_kin["accel"], 2),
            "closest_def_jerk": round(self.def_kin["jerk"], 2),
            "closest_def_closing_speed": round(self.closing_speed, 2),
            **self.ball_angles,
        }


# Short alias
Kin = Kinematics



def player_typical_speeds(games, min_frames: int = 2000) -> dict:
    """Typical (median) SkillCorner speed of each player (ft/s), as in squared2020's time Voronoi."""
    return player_top_speeds(games, quantile=0.5, min_frames=min_frames)
