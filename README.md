# Bayesian partial pooling for basketball

## Analytics Cup 2.0 - SkillCorner X Pysport

This repository presents the project authored by [Pau Grèbol Tomàs](https://www.linkedin.com/in/pau-grebol-tomas/) and [Joan Grèbol Tomàs](https://github.com/jgrebol) for the SkillCorner and Pysport Analytics Cup 2.0, for the basketball dataset.

### Introduction

During a basketball game, the outcome of a shot is affected by several factors, such as the distance to the rim, or the distance to the defender. Besides, players may not be affected by the same extent to these factors. For example, a corner specialist performs well on three-point shots, while the big center may dunk easily close to the rim despite being contested. This project aims to answer the question "What makes one shot better than another?" with this intuition in mind. 

This repository contains a information on how to run the code, and a brief summary of the methods and results. More precise explanation can be found in its [YouTube video](https://youtu.be/gsVrKHdDc10).

### Recommended Execution Pipeline

The code is in `src/`. `main.py` runs it in order: the player clustering (`src/aggregates_analysis.py`), the Bayesian shot model (`src/bayesian_shot.py`) and visualization plots (`src/ingame_prob_evaluation.py` and `src/voronoi_plot.py`). Fitted models and tables are stored in `models/` and figures in `results/`.

#### 1. Clone the repository
```bash
git clone https://github.com/pgrebolt/bayesian-pp-basketball.git
cd bayesian-pp-basketball
```

#### 2. Create a virtual environment (Python 3.11 or newer)
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install the required packages
```bash
pip install --upgrade pip
pip install -r requirements.txt
# Court drawing; installed apart because it asks for numpy < 2, which the rest does not need
pip install mplbasketball==1.0.1 --no-deps
```

#### 4. Add the SkillCorner data
Copy the SkillCorner ACB `data/` folder into `data/` (see `data/README.md`).

#### 5. Run the project
```bash
# Option 1: Show the model diagnostics and figures from the stored shot table and models
python main.py

# Option 2: Compute everything from scratch: clustering, shot parameters and bayesian inference. Show the model diagnostics and figures afterwards
python main.py --rebuild-shots --refit
```

Additional flag `--shot` can be used to specify the plotted shot in the diagnostic figures, representing the row of `models/all_shots_data.pkl` or a SkillCorner shot id (default: row 1200). The plots include the scoring probability of the shot (`results/ingame_<shot id>.png`) and a representation of the Voronoi tessellation applied to this shot (`results/voronoi_<shot id>.png`). Add `--show` to see each figure on screen as well as saving it.

### Model Performance & Commercial Benchmark

| Model | ROC-AUC  | Brier Score | Log Loss | Mean Predicted Prob. (Actual: `0.414`) |
| :--- | :---: | :---: | :---: | :---: |
| **Average Player (Complete Pooling)** | 0.668 | 0.2186 | 0.6253 | 0.414 |
| **Tactical Profile (Partial Pooling)** | **0.709** | **0.2085** | **0.6019** | **0.414** |
| **SkillCorner `shotQuality` (Commercial Benchmark)** | 0.719 | 0.2051 | 0.5939 | 0.430 |

### Methods

In order to take into account the speciality of each player, and also the difficulty of each shot, the project is divided in two main parts. In the first part, players are grouped based on their season-level offensive aggregates for the season. A side from this, the shot difficulty is evaluated using a partial pooling hierarchical Bayesian model, from which the shot-making probability is obtained, and with that the expected points-per-shot. This metric allowed us to evaluate if, in a given shot situation, a better chance was available.

#### Player clustering

Grouping players by shooting profile relied on a K-means clustering algorithm, with prior data normalization and PCA parameter reduction. The original parameters fed into the clustering pipeline were ratios mainly extracted from the shooting aggregate data, but additional information from the picks and drives datasets was used to better distinguish players' profiles.

*Notes: for players with duplicate entries due to player ID issues (18 entries), their parameters were re-computed based on all their entries. For players that played in more than one team during the season, the whole-season parameters were used. Players with less than 307 possessions played (25th percentile) were discarded for the first clustering due to low statistical representation (77 players). Their groups were later inferred. Missing values corresponding to NaN ratios were imputed with 0.*

#### Bayesian inference

The probability of scoring a shot is extracted from the logistic function applied to a weighted sum of the shot's features $$X_i$$, with $$\\beta_i$$ the weights and an intercept $$\\alpha$$: $$p_i = \\text{logistic}(\\alpha + \\boldsymbol{X}_i^\\text{T} \\times \\boldsymbol{\\beta})$$. The model infers the distribution of $$\\alpha$$ and $$\\beta_i$$ values that best reproduce the observed outcomes.

Ignoring player profiles, the weights and intercept reproduced the likelihood of scoring by an average ACB player. Cluster-informed models are based on [partial pooling hierarchical Bayesian model](https://www.codingpaths.com/bayesian/partial_pooling_demonstration/). This gives rise to a more accurate description of the shot outcome based on the shooters' preferences.

![Bar plot showing the predicted shot outcome for each group, and the average player outcome, along with the true shooting efficiency. Only group shots are considered. When considering the player cluster, the predicted probability is closer to the true shooting efficiency](./results/bayesian_profile.png)

Additional diagnostic plots are found in `results/`. *Data loading script based on [this repo](https://github.com/chenyanai/basketball-actions-detection-benchmark)*.

### Conclusion and next steps

The current hierarchical bayesian model successfully reproduces the outcome trends of the different player shooting profiles with few input data. Additionally, it evaluates the importance of each feature shaping the shot's outcome, allowing coaches to design tactics to maximize the odds of a favorable shot. To increase both the precision and accuracy of the model, the chosen features here might be updated with more informative metrics, or more shots data could also be used. Here, the available season 2025-26 aggregates were used to infer shooting groups, but other longer range aggregates might be used as well. Provided enough individual player data is available, extra partial pooling might be used to infer the personalized shot outcome.

If you use any of the codes or ideas presented here, please refer to it according to the open-source rules.

## License
Copyright © 2026 Pau Grèbol Tomàs and Joan Grèbol Tomàs. This project is licensed under the [GNU Affero General Public License v3.0 (AGPLv3)](LICENSE). If you use this code or methodology in your work, please credit and link back to this repository. For commercial licensing inquiries, contact [paugrebol@gmail.com](mailto:paugrebol@gmail.com) or [joangrebol@gmail.com](mailto:joangrebol@gmail.com).

