import pandas as pd
from pathlib import Path
from PIL import Image

p = Path("data/cassava")
df = pd.read_csv(p / "train.csv")

missing = []
bad = []
formats = {}
sizes = {}

for filename in df["image_id"]:
    f = p / "train_images" / filename

    if not f.is_file():
        missing.append(filename)
        continue

    try:
        with Image.open(f) as im:
            im.verify()

        with Image.open(f) as im:
            formats[im.format] = formats.get(im.format, 0) + 1
            sizes[im.size] = sizes.get(im.size, 0) + 1

    except Exception as e:
        bad.append((filename, str(e)))

print("CSV rows:", len(df))
print("Missing image files:", len(missing))
print("Unreadable images:", len(bad))
print("Image formats:", formats)
print("Image dimensions:", sizes)
print("First unreadable examples:", bad[:5])
