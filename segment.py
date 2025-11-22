from pathlib import Path
from PIL import Image
import numpy as np
import math
import matplotlib.pyplot as plt

input_folder_path = Path("data/images")
output_folder_path = Path("data/masks")

features = [Image.open(p).convert("RGB") for p in input_folder_path.glob("*.png")]
labels = [Image.open(p).convert("RGB") for p in output_folder_path.glob("*.png")]

class_colors = {
    "road": (61, 61, 245),
    "marking": (221, 255, 51),
    "sign": (255, 53, 94),
    "car": (255, 204, 51),
    "background": (184, 61, 245)
}

classes = {cls: [] for cls in class_colors}
total_pixels = 0

for idx, label in enumerate(labels):
    w, h = label.size
    feature = features[idx]
    total_pixels += w*h

    for i in range(w):
        for j in range(h):
            msk_pix = label.getpixel((i, j))
            feat_pix = feature.getpixel((i, j))

            for cls, color in class_colors.items():
                if msk_pix == color:
                    classes[cls].append(feat_pix)
                    break

class_count = {cls: len(colors) for cls, colors in classes.items()}

classes_stats = {}
for cls, pixel_list in classes.items():
    if len(pixel_list) == 0:
        classes_stats[cls] = {
            "mean": np.array([0, 0, 0], dtype=float),
            "std": np.array([1, 1, 1], dtype=float)
        }
        continue

    pixels = np.array(pixel_list)
    classes_stats[cls] = {
        "mean": pixels.mean(axis=0),
        "std": pixels.std(axis=0)
    }


def calc_gaussian(mean, std, x):
    exponent = -((x - mean) ** 2) / (2 * (std ** 2))
    return (1 / (math.sqrt(2 * math.pi) * std)) * math.exp(exponent)

def class_prob(pixel):
    r, g, b = pixel
    mx = 0
    res = "road"
    for cls in classes_stats:
        mean = classes_stats[cls]["mean"]
        std = classes_stats[cls]["std"]
        
        prob_r = calc_gaussian(mean[0], std[0], r)
        prob_g = calc_gaussian(mean[1], std[1], g)
        prob_b = calc_gaussian(mean[2], std[2], b)

        prob_class = class_count[cls] / total_pixels

        prob = prob_r * prob_g * prob_b * prob_class

        if prob > mx:
            mx = prob
            res = cls
    
    return res

test_path = Path("test.jpg")

test_image = Image.open(test_path).convert("RGB")
w, h = test_image.size

test_output = Image.new("RGB", (w, h), color=(0, 0, 0))

for i in range(w):
    for j in range(h):
        pixel = test_image.getpixel((i, j))
        predicted_cls = class_prob(pixel)

        if predicted_cls == "road":
            test_output.putpixel((i, j), (255, 255, 255))

test_output.save("test_output.png")

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
axes[0].imshow(test_image)
axes[0].set_title("Test Image")
axes[0].axis('off')

axes[1].imshow(test_output)
axes[1].set_title("Road Segmentation Output")
axes[1].axis('off')

plt.tight_layout()
plt.show()
