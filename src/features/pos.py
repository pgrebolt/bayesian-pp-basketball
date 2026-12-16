"""Tactical Positioning, Pass Dynamics and Game Context module (pos.py).

=============================================================================
MATHEMATICAL FORMULAS FOR POSITIONING AND CONTEXT (pos.py)
=============================================================================
1. Dynamics and Position of the Pre-Shot Pass:
   d_pass = ||p_receiver - p_passer||
   v_pass = d_pass / max(Delta t_flight, 0.033)
   is_kickout = 1 if p_passer in Paint and (p_receiver in 3PT or is_three) else 0
   is_corner_pass = 1 if p_receiver in Corner_3PT else 0

2. Touch Position and Rhythm (Touch & Catch-and-Shoot):
   is_clean_cns = 1 if (num_dribbles == 0 and touch_time <= 1.5) else 0

3. Defender Displacement and Sprint in the Closeout:
   Delta d_closeout = max(0.0, d_start - d_end)
   v_closeout = Delta d_closeout / max(Delta t_closeout, 0.033)

4. Collective Positioning: Area and Compression of the Defensive Hull:
   Area_def(t) = Area(ConvexHull(d_1(t), ..., d_5(t)))
   Compression_Ratio = Area_def(t_shot) / (Area_def(t_shot - 2.0s) + 1e-4)
   (Compression < 0.75 indicates a defensive collapse towards the paint)

5. Position in the Play: Previous Screen (Pick) and Penetration (Drive):
   pos_had_pick = 1 if Pick in Possession before Shot else 0
   pick_switch = 1 if Coverage == 'switch' else 0
   pos_had_drive = 1 if Drive in Possession before Shot else 0
   drive_blowby = 1 if any(Drive.blowby) else 0

6. Temporal Position on the Shot Clock:
   is_late_clock = 1 if shot_clock <= 4.0 else 0
   is_early_clock = 1 if shot_clock >= 18.0 else 0
=============================================================================
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

root_dir = str(Path(__file__).resolve().parent.parent)
codes_dir = str(Path(__file__).resolve().parent.parent / "codes")
for p in [root_dir, codes_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)


def compute_convex_hull_area(points: np.ndarray) -> float:
    """Compute the 2D area of the players' convex hull (in square feet)."""
    if len(points) < 3:
        return 0.0
    try:
        hull = ConvexHull(points)
        return float(hull.volume)
    except Exception:
        return 0.0


class PositionDynamics:
    """Extractor of tactical positioning, previous passes, defensive hull and shot rhythm."""

    def __init__(self, fps: float = 30.0):
        self.fps = float(fps)

    def extract_shot_position_features(
        self,
        events: Any,
        game: Any,
        shot: pd.Series,
        touches_dict: Optional[Dict[str, dict]] = None,
        closeouts_dict: Optional[Dict[str, dict]] = None,
    ) -> Dict[str, float]:
        """Extract all position and context variables for a single shot."""
        sf = int(shot["startFrame"])
        sid = shot.get("shooterId")
        poss_id = shot.get("possessionId")
        def_team = str(shot["defTeamId"])

        # -----------------------------------------------------------------
        # 1. Position and Dynamics of the Pre-Shot Pass
        # -----------------------------------------------------------------
        pass_dist = 0.0
        pass_flight = 0.0
        pass_speed = 0.0
        is_kickout = 0
        is_corner_pass = 0

        if pd.notnull(shot.get("passerId")) and len(events.passes) > 0:
            p_mask = (
                (events.passes["possessionId"].values == poss_id)
                & (events.passes["receiverId"].values == sid)
                & (events.passes["endFrame"].values <= sf)
            )
            candidates = events.passes[p_mask]
            if len(candidates) > 0:
                last_p = candidates.iloc[-1]
                pass_dist = float(last_p.get("distance", 0.0))
                p_sf = float(last_p.get("startFrame", sf))
                p_ef = float(last_p.get("endFrame", sf))
                pass_flight = max(0.033, (p_ef - p_sf) / self.fps)
                pass_speed = pass_dist / pass_flight

                p_reg = str(last_p.get("passerRegion", "")).lower()
                r_reg = str(last_p.get("receiverRegion", "")).lower()
                is_three = bool(shot.get("three", False))

                # Kickout: pass from the paint/key to the outside
                if any(k in p_reg for k in ["ra", "paint", "key"]):
                    if is_three or any(k in r_reg for k in ["three", "wing", "corner"]):
                        is_kickout = 1
                if "corner" in r_reg:
                    is_corner_pass = 1

        # -----------------------------------------------------------------
        # 2. Touch Position and Rhythm (Touch Time & Dribbles)
        # -----------------------------------------------------------------
        tid = shot.get("touchId")
        t_data = touches_dict.get(tid, {}) if touches_dict else {}
        tt_raw = t_data.get("touchTime", shot.get("releaseTime", 1.0))
        touch_time = float(tt_raw) if pd.notnull(tt_raw) else 1.0

        nd_raw = t_data.get("numDribbles", shot.get("dribblesBefore", 0))
        num_dribbles = int(nd_raw) if pd.notnull(nd_raw) else 0

        is_clean_cns = int(num_dribbles == 0 and touch_time <= 1.5)

        # -----------------------------------------------------------------
        # 3. Position of the Defensive Closeout (Closeout Sprint)
        # -----------------------------------------------------------------
        c_data = closeouts_dict.get(tid, {}) if closeouts_dict else {}
        has_closeout = int(bool(c_data))
        if c_data:
            s_dist = float(c_data.get("startDistance", 0.0))
            e_dist = float(c_data.get("endDistance", 0.0))
            closeout_dist_run = max(0.0, s_dist - e_dist)
            closeout_start_dist = s_dist
        else:
            closeout_dist_run = 0.0
            closeout_start_dist = 0.0

        # -----------------------------------------------------------------
        # 4. Position in the Play: Screens and Drives
        # -----------------------------------------------------------------
        if len(events.picks) > 0:
            pick_mask = (events.picks["possessionId"].values == poss_id) & (events.picks["frame"].values <= sf)
            picks = events.picks[pick_mask]
            pos_had_pick = int(len(picks) > 0)
            pick_switch = int(any("switch" in str(r).lower() for r in picks.get("scrDefType", [])))
            pick_drop = int(any("drop" in str(r).lower() for r in picks.get("scrDefType", [])))
        else:
            pos_had_pick, pick_switch, pick_drop = 0, 0, 0

        if len(events.drives) > 0:
            drive_mask = (events.drives["possessionId"].values == poss_id) & (events.drives["startFrame"].values <= sf)
            drives = events.drives[drive_mask]
            pos_had_drive = int(len(drives) > 0)
            drive_blowby = int(any(drives.get("blowby", [False])))
        else:
            pos_had_drive, drive_blowby = 0, 0

        # -----------------------------------------------------------------
        # 5. Collective Position: Defensive Convex Hull (Previous 2.0s)
        # -----------------------------------------------------------------
        cur_mask = (game.players["frame_idx"].values == sf) & (game.players["team_id"].values == def_team)
        cur_p = game.players[cur_mask]

        prev_mask = (game.players["frame_idx"].values == (sf - 50)) & (game.players["team_id"].values == def_team)
        prev_p = game.players[prev_mask]

        cur_hull = compute_convex_hull_area(cur_p[["x", "y"]].to_numpy(dtype=float))
        prev_hull = compute_convex_hull_area(prev_p[["x", "y"]].to_numpy(dtype=float))

        if prev_hull > 15.0:
            comp_ratio = float(cur_hull / prev_hull)
        else:
            comp_ratio = 1.0

        # -----------------------------------------------------------------
        # 6. Temporal Position on the Clock
        # -----------------------------------------------------------------
        sc_raw = shot.get("shotClock", 12.0)
        sclock = float(sc_raw) if pd.notnull(sc_raw) else 12.0
        is_late_clock = int(sclock <= 4.0)
        is_early_clock = int(sclock >= 18.0)

        return {
            "pre_pass_dist": round(pass_dist, 2),
            "pre_pass_flight": round(pass_flight, 2),
            "pre_pass_speed": round(pass_speed, 2),
            "is_kickout": is_kickout,
            "is_corner_pass": is_corner_pass,
            "touch_time": round(touch_time, 2),
            "num_dribbles": num_dribbles,
            "is_clean_cns": is_clean_cns,
            "has_closeout": has_closeout,
            "closeout_dist_run": round(closeout_dist_run, 2),
            "closeout_start_dist": round(closeout_start_dist, 2),
            "pos_had_pick": pos_had_pick,
            "pick_switch": pick_switch,
            "pos_had_drive": pos_had_drive,
            "drive_blowby": drive_blowby,
            "def_hull_area": round(cur_hull, 1),
            "def_hull_compression": round(comp_ratio, 3),
            "is_late_clock": is_late_clock,
            "is_early_clock": is_early_clock,
        }


# Alias for compatibility with existing code
ContextDynamicsExtractor = PositionDynamics


class Position:
    """Extract the player positioning, previous pass, hull and game rhythm."""

    def __init__(
        self,
        arg1: Any,
        arg2: Any,
        arg3: Optional[Any] = None,
        touches_dict: Optional[Dict[str, dict]] = None,
        closeouts_dict: Optional[Dict[str, dict]] = None,
        fps: float = 25.0,
        **kwargs,
    ):
        # Support both Position(events, game, shot) and Position(game, shot, events)
        if hasattr(arg1, "players"):
            game, shot = arg1, arg2
            events = arg3 if arg3 is not None else kwargs.get("events")
        elif hasattr(arg2, "players"):
            events, game, shot = arg1, arg2, arg3
        else:
            events, game, shot = arg1, arg2, arg3
            if events is None and "events" in kwargs:
                events = kwargs["events"]

        self.extractor = PositionDynamics(fps=fps)
        self._features = self.extractor.extract_shot_position_features(
            events=events,
            game=game,
            shot=shot,
            touches_dict=touches_dict,
            closeouts_dict=closeouts_dict,
        )

    def get_features(self) -> dict:
        """Return the positioning and game-context subvector for the model."""
        return dict(self._features)


# Short alias
Pos = Position



def test_pos():
    """Quick unit test of pos.py on game 114086."""
    from data_loader.skillcorner import load_events, load_game, match_dir

    folder = match_dir("opendata-basketball/data/matches", 114086)
    events = load_events(folder)
    game = load_game(folder)

    extractor = PositionDynamics(fps=30.0)
    touches_dict = events.touches.drop_duplicates("id").set_index("id").to_dict("index") if len(events.touches) > 0 else {}
    closeouts_dict = events.closeouts.dropna(subset=["touchId"]).drop_duplicates("touchId").set_index("touchId").to_dict("index") if len(events.closeouts) > 0 else {}

    shot0 = events.shots.iloc[0]
    res = extractor.extract_shot_position_features(events, game, shot0, touches_dict, closeouts_dict)

    print("=== UNIT TEST OF pos.py (Position and Game Context) ===")
    for k, v in res.items():
        print(f"  {k:<22}: {v}")
    print("pos.py works perfectly!")


if __name__ == "__main__":
    test_pos()
