#!/usr/bin/env python3
"""Record the byte-exact cases `NFKMLXTripoSGPreparationTests` checks TripoSG's image preparation against.

TripoSG's `scripts/image_process.py` prepares an image with OpenCV, scikit-image, torchvision and Pillow,
and the release's DINOv2 processor is transformers' `BitImageProcessor`. The port re-creates each step
from its concept; this script runs the libraries themselves as black boxes on small inputs and writes their
outputs into a Swift source file, so the CPU tests need no Python and no weights:

- `pillow`: `Image.resize` with BILINEAR, BICUBIC and LANCZOS where both axes change, including sizes
  where Pillow resamples the height first. Each such case also records that the other pass order gives
  different bytes, so the case discriminates the order.
- `area`: `cv2.resize(…, INTER_AREA)` downscales: the integer-ratio paths (2×2 and others) and the
  fractional path, including a row whose last elements fall past the four-wide vector body.
- `antialias`: torchvision's `Resize(…, antialias=True)` (bilinear) on float32 planes.
- `otsu`: `cv2.threshold(…, THRESH_BINARY + THRESH_OTSU)`.
- `components`: `skimage.measure.label` followed by `remove_small_objects(min_size=…)`.
- `contours`: `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`, the largest `cv2.contourArea`, and
  its `cv2.boundingRect`.
- `dino`: the release's `BitImageProcessor` (`feature_extractor_dinov2/preprocessor_config.json`).
- `prepare`: the reference's own `prepare_image`, with `Tensor.cuda` as the identity, on an image with a
  valid alpha, on an image over the 2,000-pixel cap, and on an opaque image whose mask comes from a
  stand-in network that returns a fixed probability map (the port's mask closure returns the same map).

Inputs come from a 32-bit linear congruential generator the tests repeat: `state = state · 1664525 +
1013904223 (mod 2³²)`, and each byte is `state >> 24`. Large outputs are recorded as a 64-bit FNV-1a hash of
their bytes (float32 values as little-endian bit patterns).

The script arms its own cap before importing anything heavy (killed past 120 s or 2 GB resident) and asserts
its input sizes first. Its imports (torch, transformers, OpenCV) put it above 200 MB, so it does not run
while `Tools/lmc/lmc.py status` reports HOLDING.

Run on the CPU in the TripoSG oracle environment (Pillow 13.0, opencv 5.1, scikit-image 0.26, torch 2.14.1,
torchvision 0.29.2, transformers 4.57.6), with the reference's `scripts/` directory:
    ~/.inferkit-validation/triposgvenv/bin/python3 -I Tools/reference-parity/triposg_preparation_cases.py \\
        --scripts "$IK_TRIPOSG_SRC/scripts" \\
        --processor "$IK_VAL_TRIPOSG/feature_extractor_dinov2/preprocessor_config.json" \\
        --output InferKitMLX/Tests/InferKitMLXTests/NFKMLXTripoSGPreparationCases.swift
"""
import argparse
import json
import os
import resource
import signal
import sys
import tempfile
import threading
import time
import uuid
import warnings

# A hard cap, armed before the heavy imports: the run is killed past 120 s or 2 GB of resident memory.
SECONDS_LIMIT = 120
RESIDENT_LIMIT_BYTES = 2 << 30


def _arm_watchdog():
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    signal.alarm(SECONDS_LIMIT)

    def watch():
        # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
        unit = 1 if sys.platform == "darwin" else 1024
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit > RESIDENT_LIMIT_BYTES:
                sys.stderr.write("triposg_preparation_cases: over the 2 GB cap, stopping\n")
                os._exit(125)
            time.sleep(0.2)

    threading.Thread(target=watch, daemon=True).start()


_arm_watchdog()

import cv2
import numpy as np
import PIL
import skimage
import torch
import torchvision
import transformers
from PIL import Image
from skimage.measure import label
from skimage.morphology import remove_small_objects
from torchvision import transforms

warnings.filterwarnings("ignore")


def lcg_bytes(seed, count):
    state = seed & 0xFFFFFFFF
    out = np.empty(count, dtype=np.uint8)
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = state >> 24
    return out


def fnv(data):
    h = 0xCBF29CE484222325
    for b in np.ascontiguousarray(data).view(np.uint8).ravel().tolist():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def hexbytes(a):
    return np.ascontiguousarray(a).astype(np.uint8).tobytes().hex()


def hexfloats(a):
    return "".join("%08x" % v for v in np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).ravel().tolist())


def packbits(mask):
    return np.packbits(np.ascontiguousarray(mask).astype(np.uint8).ravel()).tobytes().hex()


def pillow_order_height_first(w, h, W, H):
    return H < h and 2 * (W - w) > H - h


# Pillow, one axis at a time, used only to show a case discriminates the pass order.
def pil_single_axis(img, size, resample, mode):
    return np.asarray(Image.fromarray(img, mode).resize(size, resample))


FILTERS = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}


def pillow_cases():
    rows = []
    shapes = [(13, 17, 11, 9, 3), (9, 20, 16, 7, 1), (30, 40, 25, 12, 3), (21, 34, 12, 25, 3), (20, 15, 9, 11, 3),
              (7, 9, 15, 13, 1)]
    for fi, (name, resample) in enumerate(FILTERS.items()):
        for si, (w, h, W, H, ch) in enumerate(shapes):
            seed = 100 + fi * 10 + si
            img = lcg_bytes(seed, w * h * ch).reshape(h, w, ch)
            mode = "L" if ch == 1 else "RGB"
            src = img[..., 0] if ch == 1 else img
            out = np.asarray(Image.fromarray(src, mode).resize((W, H), resample))
            first = pillow_order_height_first(w, h, W, H)
            if first:
                other = pil_single_axis(pil_single_axis(src, (W, h), resample, mode), (W, H), resample, mode)
            else:
                other = pil_single_axis(pil_single_axis(src, (w, H), resample, mode), (W, H), resample, mode)
            rows.append(dict(filter=name, w=w, h=h, W=W, H=H, ch=ch, seed=seed, heightFirst=first,
                             discriminates=not np.array_equal(out, other), out=hexbytes(out)))
    # Pillow resizes RGBA through premultiplied RGBa, which single-axis calls cannot repeat; the test computes
    # the other order itself.
    w, h, W, H = 14, 22, 10, 9
    img = lcg_bytes(7, w * h * 4).reshape(h, w, 4)
    out = np.asarray(Image.fromarray(img, "RGBA").resize((W, H), Image.Resampling.LANCZOS))
    rows.append(dict(filter="lanczos", w=w, h=h, W=W, H=H, ch=4, seed=7, heightFirst=pillow_order_height_first(w, h, W, H),
                     discriminates=True, out=hexbytes(out)))
    return rows


def area_cases():
    rows = []
    shapes = [(24, 10, 4, 20, 8), (13, 11, 3, 4, 5), (12, 56, 4, 9, 48), (10, 50, 1, 8, 23), (8, 6, 4, 4, 3),
              (9, 8, 3, 3, 4), (57, 36, 4, 19, 17), (6, 39, 4, 5, 30), (40, 3, 1, 33, 2)]
    for si, (w, h, ch, W, H) in enumerate(shapes):
        seed = 200 + si
        img = lcg_bytes(seed, w * h * ch).reshape(h, w, ch)
        out = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        rows.append(dict(w=w, h=h, ch=ch, W=W, H=H, seed=seed, out=hexbytes(out), hash=0))
    # The 2,000-pixel cap's shape: 2,400 → 2,000.
    w, h, ch = 2400, 6, 4
    s = 2000 / w
    W, H = int(w * s), int(h * s)
    img = lcg_bytes(299, w * h * ch).reshape(h, w, ch)
    out = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    rows.append(dict(w=w, h=h, ch=ch, W=W, H=H, seed=299, out="", hash=fnv(out)))
    return rows


def unit_planes(seed, c, h, w):
    return (lcg_bytes(seed, c * h * w).reshape(c, h, w).astype(np.float32) / np.float32(255))


def antialias_cases():
    rows = []
    shapes = [(3, 13, 17, 7, 24), (1, 40, 32, 9, 11), (1, 24, 20, 40, 52), (3, 65, 32, 24, 52), (1, 9, 37, 2, 6)]
    for si, (c, h, w, H, W) in enumerate(shapes):
        seed = 300 + si
        x = unit_planes(seed, c, h, w)
        out = transforms.Resize((H, W), antialias=True)(torch.from_numpy(x)).numpy()
        rows.append(dict(c=c, h=h, w=w, H=H, W=W, seed=seed, out=hexfloats(out), hash=0))
    c, h, w = 3, 40, 48
    x = unit_planes(399, c, h, w)
    out = transforms.Resize((1024, 1024), antialias=True)(torch.from_numpy(x)).numpy()
    rows.append(dict(c=c, h=h, w=w, H=1024, W=1024, seed=399, out="", hash=fnv(out)))
    return rows


def otsu_input(kind, seed, w, h):
    raw = lcg_bytes(seed, w * h).astype(np.int64)
    if kind == "uniform":
        v = raw
    elif kind == "bimodal":
        v = np.where(raw < 90, 40 + raw % 30, 170 + raw % 50)
    elif kind == "two":
        v = np.where(raw < 128, 17, 201)
    elif kind == "constant":
        v = np.full_like(raw, 133)
    else:  # skewed
        v = (raw * raw * raw) // (255 * 255)
    return v.astype(np.uint8).reshape(h, w)


def otsu_cases():
    rows = []
    for si, (kind, w, h) in enumerate([("uniform", 31, 17), ("bimodal", 40, 30), ("two", 9, 7), ("constant", 5, 6),
                                       ("skewed", 50, 21), ("bimodal", 1000, 700)]):
        seed = 400 + si
        img = otsu_input(kind, seed, w, h)
        t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        rows.append(dict(kind=kind, w=w, h=h, seed=seed, threshold=int(t)))
    return rows


def density_mask(seed, w, h, threshold):
    return (lcg_bytes(seed, w * h).reshape(h, w) < threshold).astype(np.uint8)


def component_cases():
    rows = []
    for si, (w, h, threshold, removed) in enumerate([(40, 30, 100, 3), (33, 47, 120, 7), (60, 20, 140, 25), (25, 25, 90, 1)]):
        seed = 500 + si
        mask = density_mask(seed, w, h, threshold)
        cleaned = (remove_small_objects(label(mask * 255), min_size=removed) > 0).astype(np.uint8)
        rows.append(dict(w=w, h=h, seed=seed, threshold=threshold, removed=removed, out=packbits(cleaned)))
    # At the release's 200: lines of 199, 200 and 201 pixels.
    mask = np.zeros((7, 205), np.uint8)
    mask[1, 0:199] = 1
    mask[3, 0:200] = 1
    mask[5, 0:201] = 1
    cleaned = (remove_small_objects(label(mask * 255), min_size=200) > 0).astype(np.uint8)
    rows.append(dict(w=205, h=7, seed=0, threshold=0, removed=200, out=packbits(cleaned), mask=packbits(mask)))
    return rows


def contour_masks():
    masks = []
    for si, (w, h, threshold) in enumerate([(30, 20, 110), (41, 37, 150), (16, 16, 60)]):
        masks.append(density_mask(600 + si, w, h, threshold))
    tie = np.zeros((12, 20), np.uint8)
    tie[1:4, 1:4] = 1
    tie[7:10, 14:17] = 1
    masks.append(tie)
    nested = np.zeros((15, 15), np.uint8)
    nested[1:14, 1:14] = 1
    nested[3:12, 3:12] = 0
    nested[6:9, 6:9] = 1
    nested[0, 14] = 1
    masks.append(nested)
    border = np.zeros((6, 9), np.uint8)
    border[0:6, 0] = 1
    border[0, 0:9] = 1
    border[5, 4:9] = 1
    border[3, 5] = 1
    masks.append(border)
    thin = np.zeros((9, 11), np.uint8)
    for i in range(9):
        thin[i, i] = 1
    thin[4, 0:11] = 1
    masks.append(thin)
    return masks


def contour_cases():
    rows = []
    for mask in contour_masks():
        contours, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        rows.append(dict(w=mask.shape[1], h=mask.shape[0], mask=packbits(mask), doubledArea=int(round(2 * cv2.contourArea(largest))),
                         box=(x, y, w, h)))
    return rows


def dino_cases(processor_config):
    cfg = json.load(open(processor_config))
    processor = transformers.BitImageProcessor(**{k: v for k, v in cfg.items() if k != "image_processor_type"})
    rows = []
    for si, (w, h) in enumerate([(300, 700), (520, 240), (256, 256), (230, 233)]):
        seed = 700 + si
        img = lcg_bytes(seed, w * h * 3).reshape(h, w, 3)
        pixels = processor(images=Image.fromarray(img), return_tensors="np")["pixel_values"][0].transpose(1, 2, 0)
        assert pixels.dtype == np.float32
        short, long = (w, h) if w <= h else (h, w)
        size = (256, int(256 * long / short)) if w <= h else (int(256 * long / short), 256)
        resized = np.asarray(Image.fromarray(img).resize(size, Image.Resampling.BICUBIC))
        rows.append(dict(w=w, h=h, seed=seed, resizedW=size[0], resizedH=size[1], resizedHash=fnv(resized),
                         pixelHash=fnv(pixels), head=hexfloats(pixels.ravel()[:6])))
    return rows


def probability_map():
    side = 1024
    y, x = np.mgrid[0:side, 0:side]
    inside = (x - 600) ** 2 + (y - 480) ** 2 < 300 ** 2
    spot = (x - 150) ** 2 + (y - 150) ** 2 < 40 ** 2
    value = ((x * 37 + y * 11) % 64) + np.where(inside | spot, 900, 40)
    return (value.astype(np.float32) / np.float32(1024)).reshape(1, 1, side, side)


def prepare_cases(scripts):
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    sys.path.insert(0, scripts)
    import image_process

    probability = torch.from_numpy(probability_map())

    def stand_in_network(_):
        return [probability], []

    rows = []
    folder = tempfile.mkdtemp(prefix="triposg-cases-%s-" % uuid.uuid4().hex)

    def run(rgba, network):
        path = os.path.join(folder, "%s.png" % uuid.uuid4().hex)
        cv2.imwrite(path, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        out = image_process.prepare_image(path, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=network)
        return np.asarray(out)

    # A valid alpha: transparent surround, an opaque body and a soft band.
    w, h = 50, 40
    rgba = lcg_bytes(800, w * h * 4).reshape(h, w, 4).copy()
    alpha = np.zeros((h, w), np.uint8)
    alpha[8:33, 11:41] = 255
    alpha[8:16, 11:20] = lcg_bytes(801, 8 * 9).reshape(8, 9)
    rgba[..., 3] = alpha
    out = run(rgba, None)
    rows.append(dict(kind="alpha", w=w, h=h, seed=800, outW=out.shape[1], outH=out.shape[0], out=hexbytes(out), hash=fnv(out)))
    # An opaque image: the stand-in network's map is the mask.
    w, h = 48, 40
    rgba = lcg_bytes(810, w * h * 4).reshape(h, w, 4).copy()
    rgba[..., 3] = 255
    out = run(rgba, stand_in_network)
    rows.append(dict(kind="mask", w=w, h=h, seed=810, outW=out.shape[1], outH=out.shape[0], out=hexbytes(out), hash=fnv(out)))
    # Over the cap: 2,100 × 30, resized by INTER_AREA before the alpha path.
    w, h = 2100, 30
    rgba = lcg_bytes(820, w * h * 4).reshape(h, w, 4).copy()
    alpha = np.zeros((h, w), np.uint8)
    alpha[5:25, 300:1800] = 255
    rgba[..., 3] = alpha
    out = run(rgba, None)
    rows.append(dict(kind="cap", w=w, h=h, seed=820, outW=out.shape[1], outH=out.shape[0], out="", hash=fnv(out)))
    return rows


def check_sizes():
    """Every input stays small: the largest arrays are the 1024² stand-in map and the 2,400 × 6 and
    2,100 × 30 images, well under 100 MB together."""
    largest_image = max(2400 * 6 * 4, 2100 * 30 * 4, 1000 * 700, 520 * 240 * 3, 50 * 40 * 4)
    assert largest_image < 1 << 20, largest_image
    assert 1024 * 1024 * 4 * 3 < 16 << 20


def swift_string(value):
    return '"%s"' % value


def emit(cases, versions):
    lines = [
        "//",
        "//  NFKMLXTripoSGPreparationCases.swift",
        "//  InferKitMLXTests",
        "//",
        "//  Generated by Tools/reference-parity/triposg_preparation_cases.py; do not edit.",
        "//  %s" % versions,
        "//",
        "",
        "enum NFKMLXTripoSGPreparationCases {",
        "    struct PillowCase { let filter: String; let w, h, W, H, ch, seed: Int; let heightFirst, discriminates: Bool; let out: String }",
        "    struct AreaCase { let w, h, ch, W, H, seed: Int; let out: String; let hash: UInt64 }",
        "    struct AntialiasCase { let c, h, w, H, W, seed: Int; let out: String; let hash: UInt64 }",
        "    struct OtsuCase { let kind: String; let w, h, seed, threshold: Int }",
        "    struct ComponentCase { let w, h, seed, threshold, removed: Int; let out, mask: String }",
        "    struct ContourCase { let w, h: Int; let mask: String; let doubledArea: Int; let box: [Int] }",
        "    struct DinoCase { let w, h, seed, resizedW, resizedH: Int; let resizedHash, pixelHash: UInt64; let head: String }",
        "    struct PrepareCase { let kind: String; let w, h, seed, outW, outH: Int; let out: String; let hash: UInt64 }",
        "",
    ]

    def block(name, typ, rows, fields):
        lines.append("    static let %s: [%s] = [" % (name, typ))
        for row in rows:
            parts = []
            for field, kind in fields:
                value = row[field]
                if kind == "s":
                    parts.append("%s: %s" % (field, swift_string(value)))
                elif kind == "b":
                    parts.append("%s: %s" % (field, "true" if value else "false"))
                elif kind == "h":
                    parts.append("%s: 0x%016x" % (field, value))
                elif kind == "box":
                    parts.append("%s: [%d, %d, %d, %d]" % ((field,) + tuple(int(v) for v in value)))
                else:
                    parts.append("%s: %d" % (field, value))
            lines.append("        %s(%s)," % (typ, ", ".join(parts)))
        lines.append("    ]")
        lines.append("")

    block("pillow", "PillowCase", cases["pillow"], [("filter", "s"), ("w", "i"), ("h", "i"), ("W", "i"), ("H", "i"), ("ch", "i"),
                                                     ("seed", "i"), ("heightFirst", "b"), ("discriminates", "b"), ("out", "s")])
    block("area", "AreaCase", cases["area"], [("w", "i"), ("h", "i"), ("ch", "i"), ("W", "i"), ("H", "i"), ("seed", "i"),
                                               ("out", "s"), ("hash", "h")])
    block("antialias", "AntialiasCase", cases["antialias"], [("c", "i"), ("h", "i"), ("w", "i"), ("H", "i"), ("W", "i"),
                                                              ("seed", "i"), ("out", "s"), ("hash", "h")])
    block("otsu", "OtsuCase", cases["otsu"], [("kind", "s"), ("w", "i"), ("h", "i"), ("seed", "i"), ("threshold", "i")])
    for row in cases["components"]:
        row.setdefault("mask", "")
    block("components", "ComponentCase", cases["components"], [("w", "i"), ("h", "i"), ("seed", "i"), ("threshold", "i"),
                                                                ("removed", "i"), ("out", "s"), ("mask", "s")])
    block("contours", "ContourCase", cases["contours"], [("w", "i"), ("h", "i"), ("mask", "s"), ("doubledArea", "i"),
                                                          ("box", "box")])
    block("dino", "DinoCase", cases["dino"], [("w", "i"), ("h", "i"), ("seed", "i"), ("resizedW", "i"), ("resizedH", "i"),
                                               ("resizedHash", "h"), ("pixelHash", "h"), ("head", "s")])
    block("prepare", "PrepareCase", cases["prepare"], [("kind", "s"), ("w", "i"), ("h", "i"), ("seed", "i"), ("outW", "i"),
                                                        ("outH", "i"), ("out", "s"), ("hash", "h")])
    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scripts", required=True, help="the reference's scripts/ directory (image_process.py)")
    parser.add_argument("--processor", required=True, help="feature_extractor_dinov2/preprocessor_config.json")
    parser.add_argument("--output", required=True, help="the Swift file to write")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_sizes()
    cases = dict(pillow=pillow_cases(), area=area_cases(), antialias=antialias_cases(), otsu=otsu_cases(),
                 components=component_cases(), contours=contour_cases(), dino=dino_cases(args.processor),
                 prepare=prepare_cases(args.scripts))
    for row in cases["pillow"]:
        assert row["discriminates"], "a Pillow case does not discriminate the pass order: %r" % (row,)
    versions = "Pillow %s, opencv %s, scikit-image %s, torch %s, torchvision %s, transformers %s" % (
        PIL.__version__, cv2.__version__, skimage.__version__, torch.__version__, torchvision.__version__, transformers.__version__)
    with open(args.output, "w") as handle:
        handle.write(emit(cases, versions))
    print("wrote %s" % args.output)


if __name__ == "__main__":
    main()
