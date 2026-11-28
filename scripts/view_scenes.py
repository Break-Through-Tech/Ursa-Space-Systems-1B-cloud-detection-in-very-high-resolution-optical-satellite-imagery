#We need ro look at each scene side by side: RGB, Maxar's mask, OMCM's mask, and where they disagree. 



import os, sys
import numpy as np, pandas as pd, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from src.methods.omcm_detect import detect_ms

item = sys.argv[1]
row = pd.read_csv("data/labeled_scenes.csv").set_index("item_id").loc[item]

with rasterio.open(row.mask_href) as src:
    truth = src.read(1)
with rasterio.open(row.visual_href) as src:
    rgb = src.read([1, 2, 3], out_shape=(3, 1088, 1088)).transpose(1, 2, 0)

pred = detect_ms(row.visual_href.replace("-visual.tif", "-ms.tif"), out_hw=truth.shape)
cloud = truth == 2

err = np.zeros(truth.shape + (3,))
err[cloud & (pred == 1)] = [1, 1, 1]   # both say cloud
err[~cloud & (pred == 1)] = [1, 0, 0]  # OMCM false cloud
err[cloud & (pred == 0)] = [0, 0, 1]   # OMCM missed cloud
err[truth == 0] = [0.3, 0.3, 0.3]      # no data

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for a, img, title in zip(ax, [rgb, cloud, pred, err],
                         [row.event, "Maxar cloud", "OMCM cloud", "red = false, blue = missed"]):
    a.imshow(img, cmap="gray")
    a.set_title(title)
    a.axis("off")

out = f"results/view_{item.split('/')[1]}.png"
plt.savefig(out, dpi=80, bbox_inches="tight")
print("saved", out)