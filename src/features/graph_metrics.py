"""Graph theory module for 12-node basketball tracking representation.

Nodes:
  - 5 Attackers: a0 (shooter), a1, a2, a3, a4
  - 5 Defenders: d0, d1, d2, d3, d4
  - Ball: b
  - Rim: r

Computes distinct topological, spectral, and network-flow features:
  - Defensive Laplacian algebraic connectivity (shell cohesion)
  - Shooter-to-rim visual line-of-sight obstruction
  - Dynamic defensive pressure centrality
  - Bipartite matching mismatch cost (Hungarian assignment)
  - Offensive spacing and alternative pass availability
"""

from typing import Dict, Optional, Any
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_defensive_laplacian_connectivity(
    defenders_xy: np.ndarray,
    sigma: float = 12.0,
) -> float:
    """Compute algebraic connectivity (Fiedler value lambda_2) of the 5-defender subgraph.

    Edge weights: W_ij = exp(-||d_i - d_j||^2 / (2 * sigma^2)).
    Normalized Laplacian: L_norm = I - D^(-1/2) * W * D^(-1/2).

    Returns
    -------
    float: lambda_2 (second smallest eigenvalue).
           High value = tightly connected, cohesive defensive shell.
           Low value = defense stretched or broken (gaps open).
    """
    dfn = np.asarray(defenders_xy, dtype=float)
    n = len(dfn)
    if n < 2:
        return 0.0

    # Pairwise squared distances
    diff = dfn[:, np.newaxis, :] - dfn[np.newaxis, :, :]
    dist_sq = np.sum(diff ** 2, axis=-1)

    # Gaussian affinity matrix
    W = np.exp(-dist_sq / (2.0 * sigma ** 2))
    np.fill_diagonal(W, 0.0)

    # Degree matrix
    degrees = np.sum(W, axis=1)
    # Avoid zero division
    degrees[degrees < 1e-8] = 1e-8
    inv_sqrt_d = 1.0 / np.sqrt(degrees)

    # Normalized Laplacian: L_norm = I - D^(-1/2) W D^(-1/2)
    L_norm = np.eye(n) - inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :]

    # Eigenvalues in ascending order
    eigvals = np.linalg.eigvalsh(L_norm)
    # Second smallest eigenvalue
    lambda_2 = float(np.real(eigvals[1])) if len(eigvals) > 1 else 0.0
    return max(0.0, lambda_2)


def compute_shot_cone_obstruction(
    shooter_xy: np.ndarray,
    rim_xy: np.ndarray,
    defenders_xy: np.ndarray,
    cone_buffer: float = 4.0,
) -> Dict[str, float]:
    """Compute visual line-of-sight obstruction between shooter and rim.

    Checks how closely defenders sit along the straight line from shooter to basket.

    Parameters
    ----------
    shooter_xy : (2,) array [x, y]
    rim_xy : (2,) array [x, y]
    defenders_xy : (5, 2) array of defender positions
    cone_buffer : distance threshold in feet to count as direct blocker

    Returns
    -------
    dict with:
      - 'min_dist_to_shot_line': minimum perpendicular distance from any defender to the shot line.
      - 'shot_line_blockers': count of defenders within cone_buffer of the shot line (between shooter and rim).
      - 'shot_visual_blockage': aggregate angular / spatial obstruction index in [0, 1].
    """
    s = np.asarray(shooter_xy, dtype=float)
    r = np.asarray(rim_xy, dtype=float)
    dfn = np.asarray(defenders_xy, dtype=float)

    shot_vec = r - s
    shot_dist = float(np.hypot(shot_vec[0], shot_vec[1]))
    if shot_dist < 1e-6:
        return {
            "min_dist_to_shot_line": 0.0,
            "shot_line_blockers": 0,
            "shot_visual_blockage": 0.0,
        }

    shot_dir = shot_vec / shot_dist

    # Project each defender onto the shot segment: t in [0, 1]
    rel_def = dfn - s
    proj_t = np.dot(rel_def, shot_dir) / shot_dist

    # Mask for defenders strictly between shooter and rim
    between_mask = (proj_t > 0.05) & (proj_t < 0.95)

    # Perpendicular distance to the line
    perp_vec = rel_def - (np.dot(rel_def, shot_dir)[:, None] * shot_dir)
    perp_dists = np.hypot(perp_vec[:, 0], perp_vec[:, 1])

    if np.any(between_mask):
        min_perp = float(np.min(perp_dists[between_mask]))
        blockers = int(np.sum(between_mask & (perp_dists <= cone_buffer)))
        # Visual blockage: weighted by inverse distance to line and proximity to shooter
        blockage_score = float(np.sum(np.exp(-perp_dists[between_mask] ** 2 / (2.0 * 3.0 ** 2))))
    else:
        min_perp = float(np.min(perp_dists)) if len(perp_dists) > 0 else 99.0
        blockers = 0
        blockage_score = 0.0

    return {
        "min_dist_to_shot_line": round(min_perp, 3),
        "shot_line_blockers": blockers,
        "shot_visual_blockage": round(min(1.0, blockage_score / 3.0), 4),
    }


def compute_defensive_pressure_centrality(
    shooter_xy: np.ndarray,
    defenders_xy: np.ndarray,
    defenders_vel: Optional[np.ndarray] = None,
) -> float:
    """Compute dynamic defensive pressure on the shooter from all defenders.

    Pressure incorporates inverse-square distance and closing velocity towards shooter:
      P = sum_j (1 / (dist_j + 1.0)^2) * (1.0 + max(0, v_close_j))

    Returns
    -------
    float: Total pressure centrality score.
    """
    s = np.asarray(shooter_xy, dtype=float)
    dfn = np.asarray(defenders_xy, dtype=float)

    diff = s - dfn
    dists = np.hypot(diff[:, 0], diff[:, 1])

    pressure = 0.0
    for j in range(len(dfn)):
        d = dists[j]
        geom_factor = 1.0 / ((d + 1.0) ** 2)

        kin_factor = 1.0
        if defenders_vel is not None and d > 1e-6:
            v_j = defenders_vel[j]
            unit_to_shooter = diff[j] / d
            closing_speed = float(np.dot(v_j, unit_to_shooter))
            if closing_speed > 0:
                kin_factor += min(closing_speed / 5.0, 2.0)

        pressure += geom_factor * kin_factor

    return round(float(pressure), 4)


def compute_bipartite_mismatch_cost(
    attackers_xy: np.ndarray,
    defenders_xy: np.ndarray,
    shooter_idx: int = 0,
) -> Dict[str, float]:
    """Compute minimum-weight bipartite matching (Hungarian algorithm) between offense and defense.

    Returns
    -------
    dict with:
      - 'def_mismatch_total_cost': sum of distances in the optimal 5v5 assignment.
                                  High value indicates scrambled defense / broken assignments.
      - 'shooter_assignment_dist': distance between shooter and their assigned defender in the matching.
    """
    atk = np.asarray(attackers_xy, dtype=float)
    dfn = np.asarray(defenders_xy, dtype=float)

    # Cost matrix: Euclidean distances between each attacker i and defender j
    diff = atk[:, np.newaxis, :] - dfn[np.newaxis, :, :]
    cost_matrix = np.hypot(diff[:, :, 0], diff[:, :, 1])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    total_cost = float(cost_matrix[row_ind, col_ind].sum())

    # Find which defender is matched to shooter
    shooter_def_idx = col_ind[shooter_idx]
    shooter_matched_dist = float(cost_matrix[shooter_idx, shooter_def_idx])

    return {
        "def_mismatch_total_cost": round(total_cost, 3),
        "shooter_assignment_dist": round(shooter_matched_dist, 3),
    }


def compute_offensive_spacing_and_options(
    attackers_xy: np.ndarray,
    defenders_xy: np.ndarray,
    shooter_idx: int = 0,
) -> Dict[str, float]:
    """Compute offensive floor spacing and alternative pass option quality.

    Returns
    -------
    dict with:
      - 'offensive_spacing': average pairwise distance among the 5 attackers.
      - 'best_alternative_openness': distance of the most open non-shooting teammate to their nearest defender.
                                     Measures shot selection: was an open pass available?
    """
    atk = np.asarray(attackers_xy, dtype=float)
    dfn = np.asarray(defenders_xy, dtype=float)

    # 1. Pairwise distance between attackers
    atk_diff = atk[:, np.newaxis, :] - atk[np.newaxis, :, :]
    atk_dists = np.hypot(atk_diff[:, :, 0], atk_diff[:, :, 1])
    n = len(atk)
    triu_indices = np.triu_indices(n, k=1)
    avg_spacing = float(np.mean(atk_dists[triu_indices])) if len(triu_indices[0]) > 0 else 0.0

    # 2. For each non-shooting teammate, distance to closest defender
    teammate_indices = [i for i in range(n) if i != shooter_idx]
    openness_list = []
    for t_idx in teammate_indices:
        t_pos = atk[t_idx]
        d_to_defs = np.hypot(dfn[:, 0] - t_pos[0], dfn[:, 1] - t_pos[1])
        openness_list.append(float(np.min(d_to_defs)))

    best_alternative = max(openness_list) if openness_list else 0.0

    return {
        "offensive_spacing": round(avg_spacing, 3),
        "best_alternative_openness": round(best_alternative, 3),
    }


def compute_rebound_positioning(
    attackers_xy: np.ndarray,
    defenders_xy: np.ndarray,
    rim_xy: np.ndarray,
    shooter_idx: int = 0,
) -> Dict[str, float]:
    """Compute offensive rebound positioning advantage relative to the rim.

    Measures how many non-shooting offensive teammates have inside position
    (are closer to the rim than their nearest defender).

    Returns
    -------
    dict with:
      - 'off_rebound_inside_count': number of offensive teammates with inside position.
      - 'def_centroid_dist_to_rim': distance from the center of the 5 defenders to the rim.
    """
    atk = np.asarray(attackers_xy, dtype=float)
    dfn = np.asarray(defenders_xy, dtype=float)
    r = np.asarray(rim_xy, dtype=float)

    # Distances to rim
    atk_rim_dists = np.hypot(atk[:, 0] - r[0], atk[:, 1] - r[1])
    dfn_rim_dists = np.hypot(dfn[:, 0] - r[0], dfn[:, 1] - r[1])

    # Defensive centroid to rim
    def_centroid = np.mean(dfn, axis=0)
    def_centroid_rim_dist = float(np.hypot(def_centroid[0] - r[0], def_centroid[1] - r[1]))

    # For each non-shooter, check if they are closer to rim than closest defender
    n = len(atk)
    teammates = [i for i in range(n) if i != shooter_idx]
    inside_count = 0

    for t_idx in teammates:
        t_pos = atk[t_idx]
        t_rim_d = atk_rim_dists[t_idx]
        # Nearest defender to this teammate
        d_to_defs = np.hypot(dfn[:, 0] - t_pos[0], dfn[:, 1] - t_pos[1])
        c_def_idx = np.argmin(d_to_defs)
        c_def_rim_d = dfn_rim_dists[c_def_idx]

        # Inside position means teammate is closer to the basket
        if t_rim_d < c_def_rim_d:
            inside_count += 1

    return {
        "off_rebound_inside_count": int(inside_count),
        "def_centroid_dist_to_rim": round(def_centroid_rim_dist, 3),
    }


def extract_all_graph_metrics(
    attackers_xy: np.ndarray,
    defenders_xy: np.ndarray,
    rim_xy: np.ndarray,
    shooter_idx: int = 0,
    defenders_vel: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Extract complete suite of graph-theoretic metrics for one shot moment."""
    shooter_xy = attackers_xy[shooter_idx]

    fiedler = compute_defensive_laplacian_connectivity(defenders_xy)
    cone = compute_shot_cone_obstruction(shooter_xy, rim_xy, defenders_xy)
    pressure = compute_defensive_pressure_centrality(shooter_xy, defenders_xy, defenders_vel)
    bipartite = compute_bipartite_mismatch_cost(attackers_xy, defenders_xy, shooter_idx)
    spacing = compute_offensive_spacing_and_options(attackers_xy, defenders_xy, shooter_idx)
    rebound = compute_rebound_positioning(attackers_xy, defenders_xy, rim_xy, shooter_idx)

    metrics = {
        "def_shell_connectivity": round(fiedler, 4),
        "def_pressure_centrality": pressure,
        **cone,
        **bipartite,
        **spacing,
        **rebound,
    }
    return metrics


class GraphMetrics:
    """Model the play as a 12-node relational graph and extract topological metrics."""

    def __init__(
        self,
        attackers_xy: Any = None,
        defenders_xy: Any = None,
        rim_xy: np.ndarray = np.array([-40.8, 0.0]),
        shooter_idx: int = 0,
        defenders_vel: Optional[np.ndarray] = None,
        game: Any = None,
        shot: Any = None,
    ):
        # Allow GraphMetrics(game, shot) directly!
        if hasattr(attackers_xy, "players") and (defenders_xy is not None or shot is not None):
            g = attackers_xy
            s = defenders_xy if defenders_xy is not None else shot
            from utils import extract_shot_tracking_context
            ctx = extract_shot_tracking_context(g, s)
            if ctx is not None:
                attackers_xy = ctx["attackers_xy"]
                defenders_xy = ctx["defenders_xy"]
                shooter_idx = 0

        self.attackers_xy = np.asarray(attackers_xy, dtype=float)
        self.defenders_xy = np.asarray(defenders_xy, dtype=float)
        self.rim_xy = np.asarray(rim_xy, dtype=float)
        self.shooter_idx = int(shooter_idx)
        self.defenders_vel = defenders_vel

        self._features = extract_all_graph_metrics(
            attackers_xy=self.attackers_xy,
            defenders_xy=self.defenders_xy,
            rim_xy=self.rim_xy,
            shooter_idx=self.shooter_idx,
            defenders_vel=self.defenders_vel,
        )

    def get_features(self) -> dict:
        """Return the subvector of graph variables for the model."""
        return {
            "def_shell_connectivity": self._features.get("def_shell_connectivity", 0.0),
            "def_pressure_centrality": self._features.get("def_pressure_centrality", 0.0),
            "min_dist_to_shot_line": self._features.get("min_dist_to_shot_line", 0.0),
            "shot_line_blockers": self._features.get("shot_line_blockers", 0),
            "shot_visual_blockage": self._features.get("shot_visual_blockage", 0.0),
            "def_mismatch_total_cost": self._features.get("def_mismatch_total_cost", 0.0),
            "offensive_spacing": self._features.get("offensive_spacing", 0.0),
            "best_alternative_openness": self._features.get("best_alternative_openness", 0.0),
        }


# Short alias
Graph = GraphMetrics

