import cv2
import numpy as np
import train_agent as t

df = t.load_geometry_data(t.CSV_PATH)
df, _ = t.collect_all_roi_ratios(df, t.FRAMES_DIR)
for step in (t.extract_all_hsv_features, t.extract_all_edge_features,
             t.extract_all_curvature_features):
    df, summary = step(df, t.FRAMES_DIR)
    print(summary)

df.to_csv("vision_features.csv", index=False)

curved = df[df["turn"] != "Straight"]
print("Correlation:", df["visual_curvature_score"].corr(df["curvature_1_per_m"]))
print("Sign match:", (np.sign(curved["visual_curvature_score"]) ==
                      np.sign(curved["curvature_1_per_m"])).mean())

# 2 sharp left, 2 sharp right, 2 straight frames: original + mask
order = df.sort_values("curvature_1_per_m").index
straight = df[df["turn"] == "Straight"].index
picks = [*order[:2], *order[-2:], straight[0], straight[len(straight) // 2]]

rows = []
for i in picks:
    row = df.loc[i]
    img = cv2.imread(t.resolve_frame_path(row, t.FRAMES_DIR))
    roi, _ = t.crop_road_roi(img, row["roi_y_min"], row["roi_y_max"])
    mask, _ = t.compute_hsv_road_mask(roi)
    left = cv2.resize(roi, (640, 200))
    right = cv2.cvtColor(cv2.resize(mask, (640, 200)), cv2.COLOR_GRAY2BGR)
    cv2.putText(left, f"{row['image']} {row['turn']}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    rows.append(np.hstack([left, right]))

cv2.imwrite("mask_check.jpg", np.vstack(rows))
