"""MovingDrone dataset for explicit sequence paths, RGB, pose, and geometry."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from scipy.spatial.transform import Rotation

from .base import BaseSequenceDataset
from .georeferencing import world_to_dop_from_bounds


class MovingDroneDataset(BaseSequenceDataset):
    def __init__(self, sequence_paths, output="rgb", dop_year=None, **kwargs):
        self.output = output
        self.dop_year = str(dop_year) if dop_year is not None else None
        self.scene_cache = {}
        self.sequence_frame_ids = {}
        self.paths = [Path(path) for path in sequence_paths]
        super().__init__(self.paths, **kwargs)

    def _index_frame_ids(self, sequence, video_frame_count):
        if self.output == "rgb":
            return list(range(video_frame_count))
        ids = [frame_id for frame_id in sorted(self.load_poses(sequence))
               if 0 <= frame_id < video_frame_count]
        if self.output == "training":
            present = {int(path.stem.removeprefix('depth_')) for path in (sequence / 'depth').glob('depth_*.png')}
            ids = [frame_id for frame_id in ids if frame_id in present]
        self.sequence_frame_ids[sequence] = ids
        return ids

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["sequence"] = str(self.index[index][0])
        return sample

    def load_poses(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "poses" not in cache:
            with (sequence / "poses.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            poses = {}
            for row in rows:
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = Rotation.from_quat(
                    [float(row[k]) for k in ("qx", "qy", "qz", "qw")]
                ).as_matrix().astype(np.float32)
                pose[:3, 3] = [float(row[k]) for k in ("x", "y", "z")]
                quaternion = np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")], np.float32)
                poses[int(row["frame_id"])] = (pose, quaternion)
            cache["poses"] = poses
        return cache["poses"]

    def load_depths(self, sequence, frame_id):
        path = sequence / "depth" / f"depth_{frame_id:04d}.png"
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        raw = raw.astype(np.float32)
        sidecar = json.loads(path.with_suffix(".json").read_text())
        d_min = float(sidecar.get("depth_min_m", 0.0))
        ray = d_min + raw * ((float(sidecar["depth_max_m"]) - d_min) / 65535.0)
        mask = (raw > 0) & np.isfinite(ray)
        ray[~mask] = 0
        out_h, out_w = self.image_size
        ray = cv2.resize(ray, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask.astype(np.uint8), (out_w, out_h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        return torch.from_numpy(ray.copy()), torch.from_numpy(mask)

    def load_images(self, sequence, frame_ids):
        if sequence not in self._captures:
            # One worker reads one sample at a time; bound decoder RAM across tiles.
            self.close()
            self._captures[sequence] = [cv2.VideoCapture(str(sequence / "video.mp4")), None]
        height, width = self.image_size
        images = []
        for frame_id in frame_ids:
            capture, last_frame_id = self._captures[sequence]
            if last_frame_id != frame_id:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            self._captures[sequence][1] = frame_id + 1 if ok else None
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            image = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy())
            image = image.permute(2, 0, 1).float() / 255
            images.append(self.transform(image) if self.transform is not None else image)
        return torch.stack(images)

    def load_requested_fields(self, sequence, frame_ids):
        if self.output == "rgb":
            return {}
        poses = self.load_poses(sequence)
        pose_mats, quaternions = [], []
        for frame_id in frame_ids:
            pose, quaternion = poses[frame_id]
            pose_mats.append(torch.from_numpy(pose.copy()))
            quaternions.append(torch.from_numpy(quaternion.copy()))
        pose_mats = torch.stack(pose_mats)
        relative_poses = torch.linalg.inv(pose_mats[:1]) @ pose_mats
        if self.output == "training":
            native_h, native_w, raw_K = self.load_intrinsics(sequence)
            out_h, out_w = self.image_size
            K = raw_K.clone()
            K[0, 0] *= out_w / native_w
            K[1, 1] *= out_h / native_h
            K[0, 2] = (K[0, 2] + .5) * (out_w / native_w) - .5
            K[1, 2] = (K[1, 2] + .5) * (out_h / native_h) - .5
            depth_info = json.loads((sequence / "depth" / "metadata.json").read_text())
            depths = []
            for frame_id in frame_ids:
                raw = cv2.imread(str(sequence / "depth" / f"depth_{frame_id:06d}.png"),
                                 cv2.IMREAD_UNCHANGED)
                depth = raw.astype(np.float32) * float(depth_info["scale_m_per_unit"])
                depth[raw == 0] = 0
                depth = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                depths.append(torch.from_numpy(depth.copy()))
            dop = self.load_dop(sequence)
            depths = torch.stack(depths)
            return {
                "poses": relative_poses,
                "absolute_poses": pose_mats,
                "depth": depths,
                "valid_mask": torch.isfinite(depths) & (depths > 0),
                "K": K.expand(len(frame_ids), -1, -1).clone(),
                "dop_size_hw": dop["dop_size_hw"],
                "dop_gsd_xy": dop["dop_gsd_xy"],
                "world_to_dop": dop["world_to_dop"],
            }

        values = {
            "pose_c2w": pose_mats,
            "position_xyz": pose_mats[:, :3, 3],
            "quaternion_wxyz": torch.stack(quaternions),
        }
        if self.output == "pose":
            if self.mode == "frame":
                values = {key: value[0] for key, value in values.items()}
            return values

        ray_depths, masks = zip(*(self.load_depths(sequence, frame_id) for frame_id in frame_ids))
        ray_depths, masks = torch.stack(ray_depths), torch.stack(masks)
        native_h, native_w, raw_K = self.load_intrinsics(sequence)
        out_h, out_w = self.image_size
        sx, sy = out_w / native_w, out_h / native_h
        K = raw_K.clone()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + .5) * sx - .5
        K[1, 2] = (K[1, 2] + .5) * sy - .5

        h, w = self.image_size
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                torch.arange(w, dtype=torch.float32), indexing="ij")
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=0).reshape(3, -1)
        rays = torch.linalg.inv(K) @ pixels
        ray_norm = torch.linalg.vector_norm(rays, dim=0).reshape(h, w)
        z_depths, local_points = [], []
        for ray, mask in zip(ray_depths, masks):
            z = ray / ray_norm
            z[~mask] = 0
            z_depths.append(z)
            local_points.append((rays * z.reshape(1, -1)).T.reshape(h, w, 3))
        z_depths = torch.stack(z_depths)
        local_points = torch.stack(local_points)

        relative_poses = torch.linalg.inv(pose_mats[0]).unsqueeze(0) @ pose_mats
        global_points = torch.stack([
            points @ pose[:3, :3].T + pose[:3, 3]
            for points, pose in zip(local_points, relative_poses)
        ])
        norm_factor = torch.linalg.vector_norm(global_points[masks], dim=-1).mean()
        local_points /= norm_factor
        global_points /= norm_factor
        relative_poses[:, :3, 3] /= norm_factor

        dop = self.load_dop(sequence)
        world_to_dop = dop["world_to_dop"]
        values.update(
            depth_ray_m=ray_depths,
            depth_z_m=z_depths,
            K=K.expand(len(frame_ids), -1, -1).clone(),
            valid_mask=masks,
            local_points=local_points,
            global_points=global_points,
            poses=relative_poses,
            gt_norm_factor=norm_factor,
            dop_size_hw=dop["dop_size_hw"],
            world_to_dop=world_to_dop,
        )
        if self.mode == "frame":
            values = {
                key: value if key in ("gt_norm_factor", "dop_size_hw", "world_to_dop") else value[0]
                for key, value in values.items()
            }
        return values

    def load_dop(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "dop" not in cache:
            meta = json.loads((sequence / "meta.json").read_text())
            dops = meta["dops"]
            if self.dop_year is not None:
                dop = dops[f"dop_{self.dop_year}"]
            else:
                dop = next(iter(dops.values()))
            path = sequence / dop["file"]
            with rasterio.open(path) as image:
                size = torch.tensor([image.height, image.width], dtype=torch.long)
            bounds = torch.tensor(dop["bounds"], dtype=torch.float64)
            gsd = (bounds[2:] - bounds[:2]) / size.flip(0)
            cache["dop"] = {
                "dop_path": str(path),
                "dop_bounds": bounds,
                "dop_gsd_xy": gsd.float(),
                "world_to_dop": world_to_dop_from_bounds(bounds, size),
                "dop_size_hw": size,
            }
        return cache["dop"]

    def load_intrinsics(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "intrinsics" not in cache:
            intr = json.loads((sequence / "intrinsics.json").read_text())
            cache["intrinsics"] = (
                int(intr["height"]), int(intr["width"]),
                torch.tensor([[intr["fx"], 0, intr["cx"]],
                              [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=torch.float32),
            )
        return cache["intrinsics"]

    def get_scene_metadata(self, scene):
        info = super().get_scene_metadata(scene)
        sequence = Path(info["path"])
        info.update(self.load_dop(sequence))
        return info
