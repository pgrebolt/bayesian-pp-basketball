"""Names of the five K-Means shooting profiles (cluster number -> name), used by every figure.

They match the clusters of models/player_aggregates_clustered.csv (K-Means with random_state=42);
check them again if the clustering is run with other data.
"""

CLUSTER_NAMES = {
    0: "G0 · Rim Runner",
    1: "G1 · Perimeter Pull-up",
    2: "G2 · Versatile Connector",
    3: "G3 · Primary Handler",
    4: "G4 · Spot-up Specialist",
}
