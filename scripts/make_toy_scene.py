"""Generate a small, calibrated COLMAP scene for an offline training check."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


WIDTH, HEIGHT, FOCAL = 128, 96, 125.0
PRINCIPAL = np.array([WIDTH, HEIGHT]) / 2
# Coordinates use the COLMAP camera convention: right, down, forward.
CENTERS = np.array([[-0.76, 0.14, 4.25], [0.29, -0.55, 6.1], [0.785, 0.43, 3.9]])
RADII = np.array([0.79, 1.25, 0.54])
COLORS = np.array([[30, 196, 220], [245, 72, 90], [255, 176, 35]])


def shade(normal, index):
    x, y, z = normal.T
    bands = 0.8 + 0.2 * np.cos(18 * y + 3 * np.sin(5 * x + index))
    light = 0.42 + 0.58 * np.maximum(0, -0.48 * x - 0.6 * y - 0.64 * z)
    return np.rint(COLORS[index] * (bands * light)[:, None]).astype(np.uint8)


def trace(camera, rays):
    """Intersect unit-z rays with each sphere and retain the closest surface."""
    depth = np.full(len(rays), np.inf)
    rgb = np.zeros((len(rays), 3), dtype=np.uint8)
    a = np.sum(rays * rays, axis=1)
    for i, (center, radius) in enumerate(zip(CENTERS, RADII)):
        offset = center - camera
        b = np.sum(rays * offset, axis=1)
        disc = b * b - a * (offset @ offset - radius**2)
        t = (b - np.sqrt(np.maximum(0, disc))) / a
        hit = (disc >= 0) & (t < depth)
        depth[hit] = t[hit]
        normal = (t[hit, None] * rays[hit] - offset) / radius
        rgb[hit] = shade(normal, i)
    return depth, rgb


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    images, sparse = root / "images", root / "sparse" / "0"
    images.mkdir()
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {WIDTH} {HEIGHT} {FOCAL} {FOCAL} {WIDTH / 2} {HEIGHT / 2}\n"
    )

    y, x = np.indices((HEIGHT, WIDTH))
    uv = np.column_stack((x.ravel(), y.ravel())) + 0.5
    rays = np.column_stack(((uv - PRINCIPAL) / FOCAL, np.ones(len(uv))))

    # A Fibonacci lattice provides distinct points without random sampling.
    k = np.arange(2400)
    z = 1 - 2 * (k + 0.5) / len(k)
    theta = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    normals = np.column_stack((r * np.cos(theta), r * np.sin(theta), z))
    xyz = np.vstack([c + radius * normals for c, radius in zip(CENTERS, RADII)])
    colors = np.vstack([shade(normals, i) for i in range(len(CENTERS))])

    views = []
    for number, angle in enumerate(np.arange(16) * np.pi / 8, 1):
        camera = np.array([0.4 * np.cos(angle), 0.2 * np.sin(angle), 0.0])
        filename = f"view_{number:02d}.png"
        _, rgb = trace(camera, rays)
        Image.fromarray(rgb.reshape(HEIGHT, WIDTH, 3)).save(images / filename)

        # Identity rotation maps world coordinates to the camera with t = -C.
        pose = f"{number} 1 0 0 0 {-camera[0]} {-camera[1]} 0 1 {filename}"
        relative = xyz - camera
        directions = relative / relative[:, 2:]
        projected = directions[:, :2] * FOCAL + PRINCIPAL
        depth, _ = trace(camera, directions)
        visible = np.abs(depth - relative[:, 2]) < 1e-6
        visible &= np.all((projected >= 0) & (projected < [WIDTH, HEIGHT]), axis=1)
        views.append((pose, projected, visible))

    # Keep only points with at least two unoccluded image observations.
    keep = np.sum([view[2] for view in views], axis=0) >= 2
    tracks = [[] for _ in range(keep.sum())]
    with (sparse / "images.txt").open("w") as stream:
        for number, (pose, projected, visible) in enumerate(views, 1):
            observations = []
            uv_visible = projected[keep]
            for idx in np.flatnonzero(visible[keep]):
                u, v = uv_visible[idx]
                tracks[idx].append(f"{number} {len(observations)}")
                observations.append(f"{u:.6f} {v:.6f} {idx + 1}")
            print(pose, file=stream)
            print(*observations, file=stream)
    with (sparse / "points3D.txt").open("w") as stream:
        for pid, (point, color, track) in enumerate(zip(xyz[keep], colors[keep], tracks), 1):
            print(pid, *point, *color, 0, *track, file=stream)
    print(f"Created {len(views)} views and {len(tracks)} sparse points in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="New directory for the toy scene")
    args = parser.parse_args()
    try:
        generate(args.path)
    except FileExistsError:
        parser.error(f"Choose a new directory. {args.path} already exists.")
