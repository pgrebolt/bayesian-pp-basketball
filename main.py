"""Run the whole project: player clustering (K-Means), the hierarchical Bayesian shot model, and one shot drawn
on the court: its chance of scoring, and its plain Voronoi, Voronoi in time and time margin.

    python main.py                              # use the stored shot table and models, redo every figure
    python main.py --rebuild-shots --refit      # everything from the SkillCorner data (takes longer)
    python main.py --recluster                  # also run the K-Means clustering again

Options:
    --recluster      run the K-Means clustering again (models/player_aggregates_clustered.csv); it runs anyway if the file is missing
    --rebuild-shots  recompute the features of every shot from data/matches (models/all_shots_data.pkl)
    --refit          sample the two Bayesian models again (models/bayesian_shot_*.nc)
    --shot ID|ROW    shot drawn in the in-game and Voronoi figures: SkillCorner shot id or row of the shot table
                     (default: shot-191313-1-26)
    --show           open each figure on screen (the run waits until it is closed); by default they are only saved

The SkillCorner data must be in data/ (see data/README.md). Outputs go to models/ and results/.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data"
NEEDED = [DATA / "aggregates", DATA / "matches", DATA / "player_id_aliases.csv"]
CLUSTERS = ROOT / "models" / "player_aggregates_clustered.csv"


def run(script, args, env):
    print(f"\n{'=' * 60}\n{script}\n{'=' * 60}", flush=True)
    result = subprocess.run([sys.executable, str(SRC / script), *args], cwd=SRC, env=env)
    if result.returncode != 0:
        sys.exit(f"Stopped: {script} failed (exit code {result.returncode}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recluster", action="store_true", help="run the K-Means clustering again")
    parser.add_argument("--rebuild-shots", action="store_true", help="recompute the shot features from data/matches")
    parser.add_argument("--refit", action="store_true", help="sample the Bayesian models again")
    parser.add_argument("--shot", default="shot-191313-1-26",
                        help="shot drawn in the in-game and Voronoi figures: SkillCorner shot id or row of the shot table")
    parser.add_argument("--show", action="store_true", help="show the figures on screen as well as saving them")
    args = parser.parse_args()

    missing = [str(p.relative_to(ROOT)) for p in NEEDED if not p.exists()]
    if missing:
        sys.exit(f"Missing SkillCorner data: {', '.join(missing)}. See data/README.md.")

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    env = dict(os.environ)
    if not args.show:
        env["MPLBACKEND"] = "Agg"  # figures are saved without opening windows
    # Hide known, harmless library warnings
    env.setdefault("PYTHONWARNINGS", "ignore:FigureCanvasAgg is non-interactive:UserWarning,"
                   "ignore:hdi currently interprets:FutureWarning,ignore:X does not have valid feature names:UserWarning")

    if args.recluster or not CLUSTERS.exists():
        run("aggregates_analysis.py", [], env)
    else:
        print(f"\nK-Means skipped: using {CLUSTERS.relative_to(ROOT)} (--recluster to run it again)")
    run("bayesian_shot.py", [f for f, on in [("--rebuild-shots", args.rebuild_shots), ("--refit", args.refit)] if on], env)
    run("ingame_prob_evaluation.py", ["--shot", args.shot], env)
    run("voronoi_plot.py", ["--shot", args.shot], env)
    print("\nDone. Figures in results/, models and tables in models/.")


if __name__ == "__main__":
    main()
