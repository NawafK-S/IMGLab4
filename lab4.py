# ARTI404 – Image Processing (Lab 4)
# Tasks:
# 1) Rescale intensities within 3rd and 80th percentiles (moon) + histogram
# 2) Histogram equalization using exposure.equalize_hist (moon) + histogram
# 3) Histogram matching (rocket reference -> chelsea target) using skimage.data

import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, exposure, img_as_ubyte
from skimage.exposure import match_histograms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Task #1: Rescale (3rd, 80th) percentiles + histogram
# -----------------------------
moon = data.moon()  # uint8

p3, p80 = np.percentile(moon, (3, 80))
moon_rescaled = exposure.rescale_intensity(moon, in_range=(p3, p80))
moon_rescaled_u8 = img_as_ubyte(moon_rescaled)  # ensure uint8 for saving

plt.imsave(os.path.join(OUT_DIR, "task1_moon_original.png"), moon, cmap="gray")
plt.imsave(os.path.join(OUT_DIR, "task1_moon_rescaled_3_80.png"), moon_rescaled_u8, cmap="gray")

plt.figure(figsize=(8,4))
plt.hist(moon_rescaled_u8.ravel(), bins=256, range=(0,255))
plt.title("Task 1 - Moon histogram after rescale (3rd, 80th)")
plt.xlabel("gray level values")
plt.ylabel("Number of pixels")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task1_hist_moon_rescaled.png"))
plt.close()

# -----------------------------
# Task #2: Histogram equalization using exposure.equalize_hist + histogram
# -----------------------------
moon_eq = exposure.equalize_hist(moon)      # float [0,1]
moon_eq_u8 = img_as_ubyte(moon_eq)          # uint8 for saving & histogram

plt.imsave(os.path.join(OUT_DIR, "task2_moon_equalized.png"), moon_eq_u8, cmap="gray")

plt.figure(figsize=(8,4))
plt.hist(moon_eq_u8.ravel(), bins=256, range=(0,255))
plt.title("Task 2 - Moon histogram after equalize_hist")
plt.xlabel("gray level values")
plt.ylabel("Number of pixels")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task2_hist_moon_equalized.png"))
plt.close()

# -----------------------------
# Task #3: Histogram matching (rocket reference -> chelsea target)
# -----------------------------
rocket = data.rocket()
chelsea = data.chelsea()

matched = match_histograms(chelsea, rocket, channel_axis=-1)
matched_u8 = matched.astype(np.uint8)

plt.imsave(os.path.join(OUT_DIR, "task3_rocket_reference.png"), rocket)
plt.imsave(os.path.join(OUT_DIR, "task3_chelsea_target.png"), chelsea)
plt.imsave(os.path.join(OUT_DIR, "task3_chelsea_matched_to_rocket.png"), matched_u8)

print("Saved Lab 4 outputs to:", OUT_DIR)
