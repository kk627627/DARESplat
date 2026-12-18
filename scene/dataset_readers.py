#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import shutil
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import (
    read_extrinsics_text,
    read_intrinsics_text,
    qvec2rotmat,
    read_extrinsics_binary,
    read_intrinsics_binary,
    read_points3D_binary,
    read_points3D_text,
)
from utils.graphics_utils import getWorld2View2, focal2fov
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement
from scene.gaussian_model import BasicPointCloud


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}


def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for extr in cam_extrinsics.values():
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            raise ValueError(f"Undistort {intr.model} cameras to PINHOLE or SIMPLE_PINHOLE first.")

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = Path(image_path).stem
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        cam_info = CameraInfo(
            uid=uid,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=image,
            image_path=image_path,
            image_name=image_name,
            width=width,
            height=height,
        )
        cam_infos.append(cam_info)
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
    normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readColmapSceneInfo(path, images, output, llffhold=8):
    """Match the 3DGS split and keep the source dataset read-only."""
    sparse = Path(path) / "sparse" / "0"
    if (sparse / "images.bin").is_file():
        extr = read_extrinsics_binary(sparse / "images.bin")
        intr = read_intrinsics_binary(sparse / "cameras.bin")
    else:
        extr = read_extrinsics_text(sparse / "images.txt")
        intr = read_intrinsics_text(sparse / "cameras.txt")
    cams = sorted(
        readColmapCameras(extr, intr, Path(path) / images), key=lambda camera: camera.image_name
    )
    if len(cams) != len({cam.image_name for cam in cams}):
        raise ValueError("COLMAP image names must have unique stems.")
    train = [c for i, c in enumerate(cams) if i % llffhold != 0]
    test = cams[::llffhold]
    if len(train) < 2:
        raise ValueError("At least two training views are needed after the test split.")
    norm = getNerfppNorm(train)
    if not np.isfinite(norm["radius"]) or norm["radius"] <= 0:
        raise ValueError("Camera centers must be finite and have a nonzero baseline.")
    if output is None:
        return SceneInfo(None, train, test, norm, None)

    ply = output / "input.ply"
    if (sparse / "points3D.ply").exists():
        shutil.copyfile(sparse / "points3D.ply", ply)
    else:
        if (sparse / "points3D.bin").exists():
            xyz, rgb, _ = read_points3D_binary(sparse / "points3D.bin")
        else:
            xyz, rgb, _ = read_points3D_text(sparse / "points3D.txt")
        storePly(str(ply), xyz, rgb)
    cloud = fetchPly(str(ply))
    if len(cloud.points) < 4 or not np.isfinite(cloud.points).all():
        raise ValueError("Initialization requires at least four finite COLMAP points.")
    return SceneInfo(cloud, train, test, norm, str(ply))
