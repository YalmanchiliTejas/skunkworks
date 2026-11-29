"""Render a Y-up textured garment turntable using the Stage 4 software Z buffer."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np

from vton3d.schemas import Camera
from vton3d.stage4_composite.rasterize import load_scene, render_mesh


def turntable(run_dir, frames=120, fps=30, size=512):
    if frames < 3 or fps <= 0 or size < 16 or size % 2:
        raise ValueError(
            "Expected at least 3 frames, positive fps and an even size >= 16"
        )
    body, garment = load_scene(run_dir)
    vertices = np.vstack([body.vertices, garment.vertices])
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    # Fit the bounding sphere for every azimuth, including the closest surface.
    radius = np.max(np.linalg.norm(vertices - center, axis=1))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Turntable requires finite geometry with positive extent")
    distance = float(3 * radius)
    focal = float(0.46 * size * np.sqrt(distance**2 - radius**2) / radius)
    camera = Camera(
        width=size, height=size, focal_length_px=focal, translation_m=(0, 0, distance)
    )
    dest = Path(run_dir) / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as work:
        video = Path(work) / "turntable.mp4"
        with imageio.get_writer(
            video,
            format="FFMPEG",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        ) as writer:
            for yaw in np.linspace(0.0, 2 * np.pi, frames, endpoint=False):
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

                body_pose = replace(
                    body, vertices=(body.vertices - center) @ rotation.T
                )
                cloth_pose = replace(
                    garment, vertices=(garment.vertices - center) @ rotation.T
                )
                mannequin = render_mesh(body_pose, camera)
                cloth = render_mesh(cloth_pose, camera)
                image = np.full((size, size, 3), 245, dtype=np.uint8)
                solid = np.isfinite(mannequin.depth)
                image[solid] = mannequin.shaded[solid]
                visible = cloth.depth < mannequin.depth
                image[visible] = cloth.shaded[visible]
                writer.append_data(image)
        video.replace(dest / video.name)
    return dest / "turntable.mp4"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--frames", default=120, type=int)
    cli.add_argument("--fps", default=30, type=int)
    cli.add_argument("--size", default=512, type=int)
    args = cli.parse_args()
    print(turntable(**vars(args)))


if __name__ == "__main__":
    main()
