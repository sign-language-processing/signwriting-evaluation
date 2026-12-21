"""Reproducible builder for the precomputed v3 binary distance tables.

Generates both symmetric upper-triangle ``<u2`` tables shipped in ``signwriting_similarity_rs/data/``:
  1. ``glyph_visual_dist_u16.bin`` (652x652): pairwise blurred pixel cosine distance across rendered
     ISWA 2010 base glyphs via ``signwriting.visualizer.visualize.signwriting_to_image``.
  2. ``hand3d_wilor_dist_u16.bin`` (261x261): 3D anatomical handshape distance across ISWA handshapes
     ``0x100--0x204`` from WiLoR poses in ``sign-language-processing/3d-hands-benchmark``
     (``benchmark/systems/wilor/cvpr2025.npy`` and ``cvpr2025_mano.npz``).

Usage:
    python -m signwriting_evaluation.metrics.similarity_v3.build_tables --glyphs
    python -m signwriting_evaluation.metrics.similarity_v3.build_tables --hand3d \\
        --benchmark-dir /path/to/3d-hands-benchmark
    python -m signwriting_evaluation.metrics.similarity_v3.build_tables --all --verify
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter
from signwriting.visualizer.visualize import signwriting_to_image

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "signwriting_similarity_rs" / "data"
DEFAULT_BENCHMARK_BASE_URL = (
    "https://raw.githubusercontent.com/sign-language-processing/3d-hands-benchmark/master/benchmark/systems/wilor"
)

FINGERS = [
    (0, 1, 2, 3, 4),  # thumb
    (0, 5, 6, 7, 8),  # index
    (0, 9, 10, 11, 12),  # middle
    (0, 13, 14, 15, 16),  # ring
    (0, 17, 18, 19, 20),  # baby
]
TIPS = [4, 8, 12, 16, 20]


def pack_u16_triu(mat: np.ndarray) -> bytes:
    """Pack strict upper triangle of a square [0, 1] matrix into little-endian u16 bytes."""
    n = mat.shape[0]
    sym = np.clip(0.5 * (mat + mat.T), 0.0, 1.0)
    iu = np.triu_indices(n, 1)
    vals = np.rint(sym[iu] * 65535.0).astype("<u2")
    return vals.tobytes()


def build_glyph_visual_matrix(rust_data_path: Path = DATA_DIR / "rust_data.json", size: int = 32) -> np.ndarray:
    """Compute the [652 x 652] rendered glyph visual cosine distance matrix."""
    names = json.loads(rust_data_path.read_text(encoding="utf-8"))["names"]
    shapes = sorted(int(k, 16) for k in names.keys())
    n = len(shapes)
    vecs = np.zeros((n, 2 * size * size), dtype=np.float32)

    inner = size - 4
    for idx, sh in enumerate(shapes):
        fsw = f"M550x550S{sh:03x}00480x480"
        try:
            im = signwriting_to_image(fsw)
        except Exception:
            continue
        # Preserve true relative scale (cap at 1.0 so small dots stay small and large heads stay large)
        scale = min(inner / max(im.width, 1), inner / max(im.height, 1), 1.0)
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        rz = im.resize((nw, nh), Image.Resampling.BILINEAR)
        sq = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        sq.paste(rz, ((size - nw) // 2, (size - nh) // 2))
        sq_blur = sq.filter(ImageFilter.GaussianBlur(radius=0.6))
        arr = np.asarray(sq_blur, dtype=np.float32) / 255.0
        alpha = arr[:, :, 3]
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        black = (1.0 - lum) * alpha  # stroke / dark ink
        white = lum * alpha  # interior fill
        v = np.concatenate([2.0 * black.ravel(), white.ravel()])
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            vecs[idx] = v / norm

    sim = np.clip(vecs @ vecs.T, 0.0, 1.0)
    dist = (1.0 - sim).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    return dist


def normalize_palm_frame(pts: np.ndarray) -> np.ndarray:
    """Align every 21-keypoint hand into a canonical wrist-centered, scale-normalized palm frame."""
    p = pts - pts[..., 0:1, :]
    v_mid = p[..., 9, :]  # wrist -> middle MCP
    scale = np.linalg.norm(v_mid, axis=-1, keepdims=True)
    y_axis = v_mid / np.maximum(scale, 1e-8)
    z_axis = np.cross(p[..., 5, :], p[..., 17, :])
    z_axis = z_axis / np.maximum(np.linalg.norm(z_axis, axis=-1, keepdims=True), 1e-8)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.maximum(np.linalg.norm(x_axis, axis=-1, keepdims=True), 1e-8)
    rot = np.stack([x_axis, y_axis, z_axis], axis=-1)
    return np.einsum("...ij,...jk->...ik", p, rot) / np.maximum(scale[..., None], 1e-8)


def extract_anatomical_features(normed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 19 joint angles (15 flexion + 4 abduction) and 15 normalized fingertip/wrist distances."""
    ang_feats = []
    for chain in FINGERS:
        for k in range(3):
            u = normed[..., chain[k + 1], :] - normed[..., chain[k], :]
            v = normed[..., chain[k + 2], :] - normed[..., chain[k + 1], :]
            un = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
            vn = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
            ang_feats.append(np.sum(un * vn, axis=-1))
    mcp_pip = []
    for chain in FINGERS:
        v = normed[..., chain[2], :] - normed[..., chain[1], :]
        mcp_pip.append(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8))
    for k in range(4):
        ang_feats.append(np.sum(mcp_pip[k] * mcp_pip[k + 1], axis=-1))
    angles = np.stack(ang_feats, axis=-1)

    dist_feats = []
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            dist_feats.append(np.linalg.norm(normed[..., TIPS[i], :] - normed[..., TIPS[j], :], axis=-1))
    for t in TIPS:
        dist_feats.append(np.linalg.norm(normed[..., t, :], axis=-1))
    return angles, np.stack(dist_feats, axis=-1)


def build_hand3d_matrix(
    poses: np.ndarray,
    mano_pose: Optional[np.ndarray] = None,
    trim_keep: int = 4,
) -> np.ndarray:
    """Compute [261 x 261] normalized 3D handshape anatomical distance matrix from 3d-hands-benchmark poses."""
    if poses.shape[1:] != (261, 6, 21, 3):
        raise ValueError(f"Expected poses shape (N, 261, 6, 21, 3), got {poses.shape}")
    valid = np.abs(poses).sum(axis=(-1, -2)) > 1e-4
    normed = normalize_palm_frame(poses)
    angles, tip_dists = extract_anatomical_features(normed)

    hs_coords = np.zeros((261, 21, 3), dtype=np.float32)
    hs_angles = np.zeros((261, angles.shape[-1]), dtype=np.float32)
    hs_tips = np.zeros((261, tip_dists.shape[-1]), dtype=np.float32)
    hs_mano = np.zeros((261, 15, 3), dtype=np.float32) if mano_pose is not None else None

    for i in range(261):
        ori_c, ori_a, ori_t, ori_m = [], [], [], []
        for o in range(6):
            mask = valid[:, i, o]
            if mask.sum() >= 1:
                ori_c.append(np.median(normed[mask, i, o], axis=0))
                ori_a.append(np.median(angles[mask, i, o], axis=0))
                ori_t.append(np.median(tip_dists[mask, i, o], axis=0))
                if mano_pose is not None:
                    ori_m.append(np.median(mano_pose[mask, i, o], axis=0))
        if not ori_c:
            continue
        arr_c, arr_a, arr_t = np.array(ori_c), np.array(ori_a), np.array(ori_t)
        med_c = np.median(arr_c, axis=0)
        if len(arr_c) > trim_keep:
            keep = np.argsort(np.linalg.norm(arr_c - med_c[None], axis=(1, 2)))[:trim_keep]
            arr_c, arr_a, arr_t = arr_c[keep], arr_a[keep], arr_t[keep]
            if mano_pose is not None:
                ori_m = [ori_m[k] for k in keep]
        hs_coords[i] = np.median(arr_c, axis=0)
        hs_angles[i] = np.median(arr_a, axis=0)
        hs_tips[i] = np.median(arr_t, axis=0)
        if hs_mano is not None:
            hs_mano[i] = np.median(np.array(ori_m), axis=0)

    iu = np.triu_indices(261, 1)

    def norm95(mat: np.ndarray) -> np.ndarray:
        scale = float(np.percentile(mat[iu], 95))
        return np.clip(mat / max(scale, 1e-8), 0.0, 1.0)

    dc = norm95(np.linalg.norm(hs_coords[:, None] - hs_coords[None, :], axis=(2, 3)))
    da = norm95(np.linalg.norm(hs_angles[:, None] - hs_angles[None, :], axis=-1))
    dt = norm95(np.linalg.norm(hs_tips[:, None] - hs_tips[None, :], axis=-1))

    if hs_mano is not None:
        dm = norm95(np.linalg.norm(hs_mano[:, None] - hs_mano[None, :], axis=(2, 3)))
        d3d = 0.30 * dc + 0.25 * da + 0.20 * dt + 0.25 * dm
    else:
        d3d = 0.40 * dc + 0.35 * da + 0.25 * dt

    d3d = 0.5 * (d3d + d3d.T)
    np.fill_diagonal(d3d, 0.0)
    return np.clip(d3d, 0.0, 1.0).astype(np.float32)


def load_wilor_from_benchmark(
    benchmark_dir: Optional[Path] = None,
    base_url: str = DEFAULT_BENCHMARK_BASE_URL,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Load WiLoR poses (+ optional MANO pose) from a local 3d-hands-benchmark checkout or GitHub URL."""
    if benchmark_dir is not None:
        wdir = benchmark_dir / "benchmark" / "systems" / "wilor"
        poses = np.load(wdir / "cvpr2025.npy")
        mano_npz = wdir / "cvpr2025_mano.npz"
        mano = np.load(mano_npz)["mano_pose"] if mano_npz.exists() else None
        return poses, mano

    with urllib.request.urlopen(f"{base_url}/cvpr2025.npy") as resp:
        poses = np.load(io.BytesIO(resp.read()))
    mano = None
    try:
        with urllib.request.urlopen(f"{base_url}/cvpr2025_mano.npz") as resp:
            mano = np.load(io.BytesIO(resp.read()))["mano_pose"]
    except Exception as exc:
        warnings.warn(
            f"Could not download cvpr2025_mano.npz ({exc}); falling back to 21-keypoint pose-only blend.",
            RuntimeWarning,
            stacklevel=2,
        )
    return poses, mano


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify precomputed v3 binary distance tables.")
    parser.add_argument("--glyphs", action="store_true", help="Build glyph_visual_dist_u16.bin")
    parser.add_argument("--hand3d", action="store_true", help="Build hand3d_wilor_dist_u16.bin")
    parser.add_argument("--all", action="store_true", help="Build both tables")
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Local 3d-hands-benchmark checkout")
    parser.add_argument("--benchmark-url", type=str, default=DEFAULT_BENCHMARK_BASE_URL)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--verify", action="store_true", help="Verify exact byte parity without overwriting")
    args = parser.parse_args()

    do_glyphs = args.all or args.glyphs or not (args.glyphs or args.hand3d)
    do_hand3d = args.all or args.hand3d or not (args.glyphs or args.hand3d)

    if do_glyphs:
        raw = pack_u16_triu(build_glyph_visual_matrix(DATA_DIR / "rust_data.json"))
        target = args.out_dir / "glyph_visual_dist_u16.bin"
        if args.verify:
            existing = target.read_bytes()
            if raw != existing:
                raise SystemExit(f"MISMATCH on {target} ({len(raw)} vs {len(existing)} bytes)")
            print(f"OK (byte-identical): {target} ({len(raw)} bytes)")
        else:
            target.write_bytes(raw)
            print(f"Wrote {target} ({len(raw)} bytes)")

    if do_hand3d:
        poses, mano = load_wilor_from_benchmark(args.benchmark_dir, args.benchmark_url)
        raw = pack_u16_triu(build_hand3d_matrix(poses, mano))
        target = args.out_dir / "hand3d_wilor_dist_u16.bin"
        if args.verify:
            existing = target.read_bytes()
            if raw != existing:
                raise SystemExit(f"MISMATCH on {target} ({len(raw)} vs {len(existing)} bytes)")
            print(f"OK (byte-identical): {target} ({len(raw)} bytes)")
        else:
            target.write_bytes(raw)
            print(f"Wrote {target} ({len(raw)} bytes)")


if __name__ == "__main__":
    main()
