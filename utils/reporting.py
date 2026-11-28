import os
import csv
import json
from configs.honghu import NUM_CLASSES
from utils.metrics import TARGET_NAMES

def save_split_stats(class_dist_train, class_dist_test, results_dir, filename="dataset_split_summary"):
    """
    Saves per-class counts and percentages for train/test splits to CSV and JSON.
    Assumes labels are 0-indexed (0..NUM_CLASSES-1).
    """
    os.makedirs(results_dir, exist_ok=True)
    num_classes = NUM_CLASSES

    total_train = sum(int(class_dist_train.get(i, 0)) for i in range(num_classes))
    total_test  = sum(int(class_dist_test.get(i, 0))  for i in range(num_classes))

    rows = []
    for i in range(num_classes):
        name = TARGET_NAMES[i] if i < len(TARGET_NAMES) else f"class_{i}"
        tr = int(class_dist_train.get(i, 0))
        te = int(class_dist_test.get(i, 0))
        rows.append({
            "class_id": i,
            "class_name": name,
            "train_count": tr,
            "test_count": te,
            "train_pct": (100.0 * tr / total_train) if total_train > 0 else 0.0,
            "test_pct": (100.0 * te / total_test) if total_test > 0 else 0.0,
        })

    csv_path = os.path.join(results_dir, f"{filename}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(results_dir, f"{filename}.json")
    with open(json_path, "w") as f:
        json.dump({
            "num_classes": num_classes,
            "total_train": total_train,
            "total_test": total_test,
            "classes": rows
        }, f, indent=2)

    print(f"Saved dataset split summary to:\n  {csv_path}\n  {json_path}")
