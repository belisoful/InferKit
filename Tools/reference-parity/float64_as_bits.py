#!/usr/bin/env python3
"""Relabels a safetensors file's F64 arrays as I64, the int64 bit patterns of the same values.

MLX's safetensors reader refuses an F64 array, so a record a Swift test reads stores each float64 field as
its bit patterns, which the test turns back with `Double(bitPattern:)`. A float64 and its int64 bit pattern
are the same eight bytes, so the rewrite changes only the named entries' dtype in the header: every data
byte, every other header entry, and the metadata stay as they are, and the header keeps its length.

    float64_as_bits.py IN OUT [NAME ...]

With no names, every F64 array is relabeled. The script refuses a named array that is not F64, an output
that exists, and an output equal to the input. It reads and writes the file with the standard library only.
"""

import json
import os
import struct
import sys


def main(arguments):
    if len(arguments) < 2:
        sys.exit(__doc__)
    source, target, names = arguments[0], arguments[1], set(arguments[2:])
    if os.path.abspath(source) == os.path.abspath(target):
        sys.exit("the output must be a new file")
    if os.path.exists(target):
        sys.exit(f"{target} exists")
    with open(source, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        raw = handle.read(length)
        header = json.loads(raw)
        chosen = names or {name for name, entry in header.items() if name != "__metadata__" and entry["dtype"] == "F64"}
        for name in sorted(chosen):
            entry = header.get(name)
            if entry is None or entry.get("dtype") != "F64":
                sys.exit(f"{name} is not an F64 array of {source}")
        text = raw.decode("utf-8")
        for name in sorted(chosen):
            entry = header[name]
            old = json.dumps({name: entry}, separators=(",", ":"))[1:-1]
            if text.count(old) != 1:
                sys.exit(f"{name}'s header entry is not written compactly once; refusing to rewrite it")
            relabeled = dict(entry, dtype="I64")
            text = text.replace(old, json.dumps({name: relabeled}, separators=(",", ":"))[1:-1])
        rewritten = text.encode("utf-8")
        assert len(rewritten) == length, "the dtype labels have one length, so the header keeps its own"
        with open(target, "xb") as out:
            out.write(struct.pack("<Q", length))
            out.write(rewritten)
            while True:
                block = handle.read(1 << 24)
                if not block:
                    break
                out.write(block)
    for name in sorted(chosen):
        print(f"{name}: F64 → I64")


if __name__ == "__main__":
    main(sys.argv[1:])
