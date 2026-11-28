import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import evaluate
from src.methods.registry import get_detector
from src.tiling import read_scene

IDS = [
    "17/031331211313/10300100F58F2200",  # Milton
    "38/302000110111/105001002A31C400",  # Emnati
    "36/213113323301/105001002B1CF100",  # South Africa
]

scenes = pd.read_csv(ROOT / "data" / "labeled_scenes.csv").drop_duplicates("item_id").set_index("item_id")

for item_id in IDS:
    row = scenes.loc[item_id]
    image, mask, _ = read_scene(row["visual_href"], row["mask_href"])
    valid = mask != 0
    truth = mask == 2
    for m in ["rgb", "hot", "dcp", "omcm"]:
        fn = get_detector(m)
        if m == "omcm":
            ms = row["visual_href"].replace("-visual.tif", "-ms.tif")
            pred = fn.detect_scene(ms, out_hw=mask.shape)
        else:
            pred = fn(image)
        s = evaluate(pred, truth, valid)
        print(f"{row['event']:<25} {m:<5} P {s['precision']:.2f}  R {s['recall']:.2f}  F1 {s['f1']:.2f}")
