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

import random
import json
from pathlib import Path
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel as GaussianModel
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON


class Scene:
    """Load a COLMAP scene. All generated files go in the run directory."""

    def __init__(self, args, gaussians, load_iteration=None, shuffle=True):
        self.model_path = args.model_path
        self.gaussians = gaussians
        root = Path(self.model_path)
        training = load_iteration is None
        info = readColmapSceneInfo(args.source_path, args.images, root if training else None)
        self.cameras_extent = info.nerf_normalization["radius"]
        if training:
            records = [
                camera_to_JSON(i, cam)
                for i, cam in enumerate(info.test_cameras + info.train_cameras)
            ]
            (root / "cameras.json").write_text(json.dumps(records))
        if shuffle:
            random.shuffle(info.train_cameras)
            random.shuffle(info.test_cameras)
        self.test_cameras = cameraList_from_camInfos(info.test_cameras, 1.0, args)
        if training:
            self.train_cameras = cameraList_from_camInfos(info.train_cameras, 1.0, args)
            gaussians.create_from_pcd(info.point_cloud, self.cameras_extent)
        else:
            self.train_cameras = []
            gaussians.load_ply(str(self.model_file(load_iteration)))

    def model_file(self, iteration):
        return Path(self.model_path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"

    def save(self, iteration):
        self.gaussians.save_ply(str(self.model_file(iteration)))

    def getTrainCameras(self):
        return self.train_cameras

    def getTestCameras(self):
        return self.test_cameras
