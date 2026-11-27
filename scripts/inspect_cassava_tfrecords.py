import struct
from pathlib import Path
import google_crc32c

def read_varint(data, pos):
    value = shift = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        value |= (b & 127) << shift
        if not b & 128:
            return value, pos
        shift += 7
    raise ValueError("Invalid protobuf varint")

def fields(data):
    pos = 0
    while pos < len(data):
        tag, pos = read_varint(data, pos)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = read_varint(data, pos)
        elif wire == 2:
            length, pos = read_varint(data, pos)
            value = data[pos:pos + length]
            pos += length
        elif wire == 1:
            value = data[pos:pos + 8]
            pos += 8
        elif wire == 5:
            value = data[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire}")
        yield number, wire, value

def inspect(path):
    print(f"\nFILE: {path}")
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) != 12:
            print("Incomplete TFRecord header")
            return
        length = struct.unpack("<Q", header[:8])[0]
        length_crc = struct.unpack("<I", header[8:])[0]
        expected = google_crc32c.value(header[:8])
        masked = (((expected >> 15) | (expected << 17)) + 0xA282EAD8) & 0xffffffff
        if length_crc != masked:
            print("Length CRC: FAILED")
            return
        payload = f.read(length)
        data_crc_bytes = f.read(4)
        if len(payload) != length or len(data_crc_bytes) != 4:
            print("Incomplete first record")
            return
        actual = google_crc32c.value(payload)
        masked = (((actual >> 15) | (actual << 17)) + 0xA282EAD8) & 0xffffffff
        stored = struct.unpack("<I", data_crc_bytes)[0]
        print("First record CRC:", "PASS" if stored == masked else "FAIL")
        example_fields = list(fields(payload))
        features = next((v for n, w, v in example_fields if n == 1 and w == 2), None)
        if features is None:
            print("No Example.features field found")
            return
        for n, w, entry in fields(features):
            if n != 1 or w != 2:
                continue
            parts = list(fields(entry))
            key = next((v.decode("utf-8", "replace") for fn, fw, v in parts if fn == 1 and fw == 2), "?")
            feature = next((v for fn, fw, v in parts if fn == 2 and fw == 2), b"")
            kinds = {1: "bytes_list", 2: "float_list", 3: "int64_list"}
            feature_fields = list(fields(feature))
            kind = next((kinds.get(fn, f"field_{fn}") for fn, fw, _ in feature_fields if fn in kinds), "empty")
            print(f"Feature: {key!r} ({kind})")

root = Path("data/cassava")
train = sorted((root / "train_tfrecords").glob("*.tfrec"))
test = sorted((root / "test_tfrecords").glob("*.tfrec"))
if train:
    inspect(train[0])
if test:
    inspect(test[0])
