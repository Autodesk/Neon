#!/usr/bin/env python3
"""Python port of examples/salt_pepper_filter.cu (Dense grid, one or more GPUs).

Loads a grayscale PGM, corrupts it with salt-and-pepper noise, applies a 3×3
median filter in the x/z plane with ``@carbon.kernel``, and reports PSNR
before/after denoising. Optional PGM output mirrors the C++ CLI.

Layout matches the C++ example: the image is stored as a Dense grid with extent
(width, 1, height), so multi-GPU runs split along image rows (z) and the skeleton
exchanges the one-row halo the median stencil needs.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from _carbon_env import require_libcarbonpy, require_warp, repo_root, setup_paths
from pgm_io import load_pgm, save_pgm

setup_paths()


@dataclass
class CliOptions:
    input_path: str
    output_path: str | None
    noisy_output_path: str | None
    salt_prob: float
    pepper_prob: float
    seed: int


class Lcg:
    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFF

    def next_unit(self) -> float:
        self._state = (self._state * 1664525 + 1013904223) & 0xFFFFFFFF
        return float(self._state) * (1.0 / 4294967296.0)


def parse_args(argv: list[str] | None = None) -> CliOptions:
    root = repo_root()
    default_input = os.path.join(root, "examples", "data", "astronaut.pgm")
    parser = argparse.ArgumentParser(
        description="Carbon Python salt-and-pepper median filter (Dense grid)"
    )
    parser.add_argument(
        "--input",
        default=default_input,
        help=f"PGM (P5) input image (default: {default_input})",
    )
    parser.add_argument("--output", default=None, help="Write filtered PGM")
    parser.add_argument("--noisy-output", default=None, help="Write noisy PGM")
    parser.add_argument("--salt-prob", type=float, default=0.05, help="White pixel fraction")
    parser.add_argument(
        "--pepper-prob", type=float, default=0.05, help="Black pixel fraction"
    )
    parser.add_argument(
        "--seed", type=lambda s: int(s, 0), default=0xC0FFEE, help="LCG seed (default 0xC0FFEE)"
    )
    args = parser.parse_args(argv)
    if args.salt_prob + args.pepper_prob > 1.0:
        parser.error("--salt-prob + --pepper-prob exceeds 1.0")
    return CliOptions(
        input_path=args.input,
        output_path=args.output,
        noisy_output_path=args.noisy_output,
        salt_prob=args.salt_prob,
        pepper_prob=args.pepper_prob,
        seed=args.seed,
    )


def apply_noise(pixels: list[float], opts: CliOptions) -> tuple[list[float], int, int]:
    rng = Lcg(opts.seed)
    pepper_thr = opts.pepper_prob
    salt_thr = opts.pepper_prob + opts.salt_prob
    noisy = list(pixels)
    pepper_count = 0
    salt_count = 0
    for i in range(len(noisy)):
        r = rng.next_unit()
        if r < pepper_thr:
            noisy[i] = 0.0
            pepper_count += 1
        elif r < salt_thr:
            noisy[i] = 1.0
            salt_count += 1
    return noisy, pepper_count, salt_count


def psnr_db(mse: float) -> float:
    if mse <= 0.0:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    root = setup_paths()
    require_libcarbonpy(root)
    wp = require_warp()

    import carbon  # noqa: WPS433

    img = load_pgm(opts.input_path)
    noisy_pixels, pepper_count, salt_count = apply_noise(img.pixels, opts)
    width, height = img.width, img.height

    gate = carbon.init(enable_warp=True)
    if gate.lib.carbonpy_device_count() <= 0:
        print("salt_pepper_filter: no CUDA devices visible")
        return 1

    vec9 = wp.types.vector(length=9, dtype=wp.float32)

    @carbon.kernel
    def upload(loader, f, src, img_width: int):
        fh = loader.write(f)
        pixels = loader.array(src)

        @loader.compute
        def body(idx: Any):
            g = fh.global_idx(idx)
            fh.write(idx, 0, pixels[carbon.ops.get_z(g) * img_width + carbon.ops.get_x(g)])

    @carbon.kernel
    def median_filter(loader, noisy, out):
        nh = loader.read_stencil(noisy)
        oh = loader.write(out)

        @loader.compute
        def body(idx: Any):
            vals = vec9()
            n = int(0)
            # 3x3 window in the x/z plane. Pixels lie in [0, 1]; the -1 alternative marks
            # neighbours outside the image.
            for d in range(9):
                v = nh.read_ngh(idx, d % 3 - 1, 0, d // 3 - 1, 0, wp.float32(-1.0))
                if v >= wp.float32(0.0):
                    vals[n] = v
                    n += 1
            for i in range(1, 9):
                if i < n:
                    j = i
                    while j > 0 and vals[j] < vals[j - 1]:
                        t = vals[j]
                        vals[j] = vals[j - 1]
                        vals[j - 1] = t
                        j -= 1
            oh.write(idx, 0, vals[n // 2])

    system = carbon.System(gate)
    devices = system.devices
    dense = carbon.Dense(system, width, 1, height, halo_radius=1)
    clean_field = dense.new_field(1, dtype=wp.float32)
    noisy_field = dense.new_field(1, dtype=wp.float32)
    out_field = dense.new_field(1, dtype=wp.float32)

    kernels = []
    for field, pixels in ((clean_field, img.pixels), (noisy_field, noisy_pixels)):
        host = np.asarray(pixels, dtype=np.float32)
        per_gpu = [wp.array(host, device=f"cuda:{d}") for d in devices]
        with upload(field, per_gpu if len(devices) > 1 else per_gpu[0], width) as k:
            k.run()
    wp.synchronize()

    median = median_filter(noisy_field, out_field)
    kernels.append(median)
    skeleton = carbon.Skeleton(system)
    skeleton.sequence("median", [median], occ=carbon.OCC.standard())
    skeleton.run()

    def as_image(field) -> np.ndarray:
        return field.to_numpy()[0][:, 0, :].T.reshape(-1)

    clean_np = as_image(clean_field)
    noisy_np = as_image(noisy_field)
    filt_np = as_image(out_field)

    mse_noisy = float(np.mean((noisy_np - clean_np) ** 2))
    mse_filtered = float(np.mean((filt_np - clean_np) ** 2))

    print(f"salt_pepper_filter: loaded {opts.input_path} ({width} x {height}) on {len(devices)} GPU(s)")
    print(
        f"salt_pepper_filter: seed=0x{opts.seed:08x} pepper={pepper_count} salt={salt_count}"
    )
    print(
        f"salt_pepper_filter: PSNR noisy    vs clean = {psnr_db(mse_noisy):6.2f} dB "
        f"(MSE = {mse_noisy:.4e})"
    )
    print(
        f"salt_pepper_filter: PSNR filtered vs clean = {psnr_db(mse_filtered):6.2f} dB "
        f"(MSE = {mse_filtered:.4e})"
    )

    ok = mse_filtered < mse_noisy
    if not ok:
        print(
            "salt_pepper_filter: filter did not reduce MSE "
            f"({mse_filtered:.4e} >= {mse_noisy:.4e})"
        )

    if opts.noisy_output_path:
        save_pgm(opts.noisy_output_path, width, height, noisy_pixels)
        print(f"salt_pepper_filter: wrote noisy image to {opts.noisy_output_path}")
    if opts.output_path:
        save_pgm(opts.output_path, width, height, filt_np.tolist())
        print(f"salt_pepper_filter: wrote filtered image to {opts.output_path}")

    skeleton.delete()
    for k in kernels:
        k.delete()
    for obj in (out_field, noisy_field, clean_field, dense, system):
        obj.delete()

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
