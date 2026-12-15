
import os
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / "model_cache" / "clip"

import open_clip.factory as open_clip_factory

original_download = open_clip_factory.download_pretrained

def download_with_project_cache(config, *args, **kwargs):
    kwargs["cache_dir"] = str(CACHE_DIR)
    return original_download(config, *args, **kwargs)

open_clip_factory.download_pretrained = download_with_project_cache

import torch
import matplotlib.pyplot as plt
from PIL import Image
from anomalib.models.image.winclip.torch_model import WinClipModel

device = "cuda" if torch.cuda.is_available() else "cpu"

model = WinClipModel(
    class_name="steel plate",
    apply_transform=True
).to(device)

model.eval()

# Laad testafbeelding
image_path = PROJECT_DIR / "images" / "anomaly_image_30.jpg"
image = Image.open(image_path).convert("RGB")

# Voorbewerking met WinCLIP-transformatie
transform = model.transform
input_tensor = transform(np.array(image)).unsqueeze(0).to(device)

# Voorspelling
with torch.no_grad():
    prediction = model(input_tensor)

# Resultaten ophalen
if hasattr(prediction, "pred_score"):
    anomaly_score = prediction.pred_score
    anomaly_map = prediction.anomaly_map
else:
    print("Type prediction:", type(prediction))
    print("Aantal waarden:", len(prediction))
    print("Vormen:", [x.shape for x in prediction])
    raise ValueError("Onverwachte uitvoer van WinCLIP")

score = anomaly_score.squeeze().item()
anomaly_map = anomaly_map.squeeze().cpu().numpy()

print(f"Anomaly score: {score:.4f}")

# Visualiseer afbeelding en anomaliekaart
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original steel plate")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(anomaly_map, cmap="jet")
plt.title(f"Anomaly map (score: {score:.4f})")
plt.axis("off")

plt.tight_layout()
plt.show()
