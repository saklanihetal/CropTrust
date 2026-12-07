import hashlib
from pathlib import Path
from collections import defaultdict
import csv

root = Path("data/cassava/train_images")
groups = defaultdict(list)

files = sorted(root.glob("*"))

for i, path in enumerate(files, 1):
    if not path.is_file():
        continue

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    groups[digest].append(path.name)

    if i % 2000 == 0:
        print(f"Processed {i}/{len(files)} images")

duplicates = {
    digest: names
    for digest, names in groups.items()
    if len(names) > 1
}

output = Path("reports/audit/cassava_exact_duplicates.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sha256", "image_names", "duplicate_count"])

    for digest, names in duplicates.items():
        writer.writerow([digest, "|".join(names), len(names)])

print("\nTotal images:", len(files))
print("Unique SHA-256 hashes:", len(groups))
print("Duplicate groups:", len(duplicates))
print("Images in duplicate groups:", sum(map(len, duplicates.values())))
print("Report:", output)
