import pandas as pd

df = pd.read_csv("results/omcm_tiles.csv")
df = df[df["error"].isna()].dropna(subset=["precision", "recall"])

for col in ["precision", "recall", "cloud_frac"]:
    df[col] = df[col] * df["n_valid"]

scenes = df.groupby(["event", "item_id"])[["precision", "recall", "cloud_frac", "n_valid"]].sum()
for col in ["precision", "recall", "cloud_frac"]:
    scenes[col] = scenes[col] / scenes["n_valid"]

print("Scenes scored:", len(scenes))

cloudy = scenes[(scenes["cloud_frac"] > 0.1) & (scenes["n_valid"] > 0.8 * 2176**2)].drop(columns="n_valid").round(2)
print("\nLowest precision:\n", cloudy.sort_values("precision").head(5))
print("\nLowest recall:\n", cloudy.sort_values("recall").head(5))
