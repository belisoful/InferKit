#!/usr/bin/env python3
"""Records MLX Python's fused float32 `scaled_dot_product_attention` on seeded queries, keys, and values at the
shapes MIDI's image towers attend (16 heads of 64; DINOv2 1370 tokens, CLIP 257), for
`NFKMLXFloat32AttentionOrderTests` to compare against mlx-swift's kernel element for element. Run under the
`mlxlm` interpreter of Tools/validation-assets/manifest.json:

    mlx_sdpa_record.py <output.safetensors>"""
import sys

import mlx.core as mx
import numpy as np


def main():
    out = sys.argv[1]
    generator = np.random.default_rng(23)
    arrays = {}
    for name, length in (("dino", 1370), ("clip", 257)):
        for part in ("queries", "keys", "values"):
            values = generator.standard_normal((1, 16, length, 64)) * generator.uniform(0.5, 3, (1, 16, 1, 1))
            arrays[f"{name}.{part}"] = mx.array(values.astype(np.float32))
        output = mx.fast.scaled_dot_product_attention(arrays[f"{name}.queries"], arrays[f"{name}.keys"],
                                                      arrays[f"{name}.values"], scale=0.125)
        arrays[f"{name}.output"] = output
    mx.eval(arrays)
    mx.save_safetensors(out, arrays)
    print(f"mlx {mx.__version__}, recorded {sorted(arrays)} to {out}")


if __name__ == "__main__":
    main()
