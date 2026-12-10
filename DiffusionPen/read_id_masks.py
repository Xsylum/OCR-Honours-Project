import os, cv2, json, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # script lives in DiffusionPen/
OUT = os.path.join(ROOT, "final_output_labels")
jsonl = "labels_shard0.jsonl"

entry = json.loads(open(jsonl).readline())
ids = cv2.imread(os.path.join(OUT, entry["id_mask"]), cv2.IMREAD_UNCHANGED)
img = cv2.imread(os.path.join(OUT, entry["image_file"]))
print(os.path.join(OUT, entry["id_mask"]), os.path.exists(os.path.join(OUT, entry["id_mask"])))

print("mask:", ids.dtype, ids.shape, "| image:", img.shape, "| json size (W,H):", entry["image_size"])
print("ids present:", np.unique(ids).tolist())          # expect [0, 1, 2, ..., N]
items = entry["words"] + entry["extra_words"]
print("items in json:", len(items))
for k, it in enumerate(items, 1):
    print(k, it["text"], "pixels:", int((ids == k).sum()), "box:", it["box"])

# viewable version: a different colour per id, blended over the label
rng = np.random.default_rng(0)
palette = rng.integers(60, 255, (len(items) + 1, 3), dtype=np.uint8)
palette[0] = 0
color = palette[ids]
cv2.imwrite("ids_check.png", cv2.addWeighted(img, 0.6, color, 0.4, 0))