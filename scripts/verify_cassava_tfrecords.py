import struct
from pathlib import Path
import google_crc32c

def masked_crc(data):
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xffffffff

def verify(path):
    records = 0
    errors = []

    with open(path, "rb") as f:
        while True:
            header = f.read(12)

            if not header:
                break

            if len(header) != 12:
                errors.append("Incomplete record header")
                break

            length = struct.unpack("<Q", header[:8])[0]
            stored_length_crc = struct.unpack("<I", header[8:])[0]

            if stored_length_crc != masked_crc(header[:8]):
                errors.append(f"Length CRC failure at record {records}")
                break

            payload = f.read(length)
            data_crc = f.read(4)

            if len(payload) != length or len(data_crc) != 4:
                errors.append(f"Truncated record {records}")
                break

            stored_data_crc = struct.unpack("<I", data_crc)[0]

            if stored_data_crc != masked_crc(payload):
                errors.append(f"Data CRC failure at record {records}")
                break

            records += 1

    return records, errors

root = Path("data/cassava")
paths = sorted(root.glob("**/*.tfrec"))

total = 0
failed = 0

for path in paths:
    count, errors = verify(path)
    total += count

    if errors:
        failed += 1

    print(f"{path.name}: records={count}, errors={len(errors)}")
    for error in errors:
        print("  ERROR:", error)

print("\nTotal TFRecord files:", len(paths))
print("Total valid records:", total)
print("Files with errors:", failed)
