import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("vision_features.csv")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1. Vision feature vs ground truth (the main validation plot)
ax = axes[0, 0]
ax.scatter(df["curvature_1_per_m"], df["road_center_offset"], s=12)
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
ax.set_xlabel("True curvature (1/m)  [- left, + right]")
ax.set_ylabel("road_center_offset")
ax.set_title("Vision feature vs ground truth")

# 2. Both signals along the road
ax = axes[0, 1]
ax.plot(df["distance_m"], df["curvature_1_per_m"], label="True curvature", color="tab:blue")
ax.set_xlabel("Distance (m)")
ax.set_ylabel("True curvature (1/m)", color="tab:blue")
ax2 = ax.twinx()
ax2.plot(df["distance_m"], df["road_center_offset"], label="road_center_offset", color="tab:red", alpha=0.7)
ax2.set_ylabel("road_center_offset", color="tab:red")
ax.set_title("Ground truth and vision signal along the road")

# 3. Adaptive ROI limits per frame
ax = axes[1, 0]
ax.plot(df["frame"], df["roi_y_min"], label="roi_y_min")
ax.plot(df["frame"], df["roi_y_max"], label="roi_y_max")
ax.set_xlabel("Frame")
ax.set_ylabel("Ratio of image height")
ax.set_title("Adaptive ROI per frame")
ax.legend()

# 4. Road mask coverage and edge density
ax = axes[1, 1]
ax.plot(df["frame"], df["hsv_road_mask_ratio"], label="hsv_road_mask_ratio")
ax.plot(df["frame"], df["canny_edge_density"] * 100, label="canny_edge_density x100")
ax.set_xlabel("Frame")
ax.set_title("Road mask coverage and Canny edge density")
ax.legend()

plt.tight_layout()
plt.savefig("component2_plots.png", dpi=150)
print("Saved component2_plots.png")