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
import sys
from PIL import Image
from typing import NamedTuple
from tqdm import tqdm
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path

# `plyfile` 在某些评估/运行环境中可能缺失；这里提供一个轻量fallback，
# 仅支持本项目常见的 points3D.ply：binary_little_endian + vertex(x,y,z,nx,ny,nz,red,green,blue)。
try:
    from plyfile import PlyData, PlyElement  # type: ignore
except Exception:  # pragma: no cover
    PlyData = None
    PlyElement = None
from utils.sh_utils import SH2RGB
from utils.graphics_utils import BasicPointCloud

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
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]

        image = Image.open(image_path)
     
        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def _fetch_ply_fallback_binary_le(path: str) -> BasicPointCloud:
    """
    轻量PLY读取：binary_little_endian，仅解析 vertex element。
    支持属性：
    - float x y z
    - float nx ny nz (可缺失)
    - uchar red green blue (可缺失)
    """
    import struct

    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Invalid PLY: unexpected EOF in header")
            header_lines.append(line.decode("ascii", errors="replace").strip())
            if header_lines[-1] == "end_header":
                break

        if header_lines[0].strip() != "ply":
            raise ValueError("Invalid PLY: missing 'ply' magic")

        fmt = None
        vcount = None
        in_vertex = False
        props: list[tuple[str, str]] = []
        for ln in header_lines:
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex"):
                vcount = int(ln.split()[2])
                in_vertex = True
            elif ln.startswith("element ") and not ln.startswith("element vertex"):
                in_vertex = False
            elif in_vertex and ln.startswith("property "):
                parts = ln.split()
                # property <type> <name>
                if len(parts) >= 3:
                    props.append((parts[1], parts[2]))

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format in fallback: {fmt}")
        if vcount is None:
            raise ValueError("Invalid PLY: missing vertex count")

        type_map = {
            "char": ("b", 1),
            "uchar": ("B", 1),
            "short": ("h", 2),
            "ushort": ("H", 2),
            "int": ("i", 4),
            "uint": ("I", 4),
            "float": ("f", 4),
            "double": ("d", 8),
        }
        fmt_chars = []
        offsets = {}
        stride = 0
        for t, name in props:
            if t not in type_map:
                raise ValueError(f"Unsupported PLY property type in fallback: {t}")
            c, sz = type_map[t]
            offsets[name] = (stride, t)
            fmt_chars.append(c)
            stride += sz

        unpack = struct.Struct("<" + "".join(fmt_chars)).unpack_from

        positions = np.zeros((vcount, 3), dtype=np.float32)
        normals = np.zeros((vcount, 3), dtype=np.float32)
        colors = np.zeros((vcount, 3), dtype=np.float32)

        # 读取逐点
        data = f.read(vcount * stride)
        if len(data) < vcount * stride:
            raise ValueError("Invalid PLY: vertex data truncated")

        def _get(idx: int, name: str, default=0.0):
            if name not in offsets:
                return default
            # unpack gives a full tuple; we want property by index in props
            # To avoid per-prop searching, compute prop index once:
            return None

        # 建立 name->prop_index
        name_to_i = {name: i for i, (_t, name) in enumerate(props)}

        for i in range(vcount):
            row = unpack(data, i * stride)
            # xyz
            positions[i, 0] = float(row[name_to_i["x"]]) if "x" in name_to_i else 0.0
            positions[i, 1] = float(row[name_to_i["y"]]) if "y" in name_to_i else 0.0
            positions[i, 2] = float(row[name_to_i["z"]]) if "z" in name_to_i else 0.0
            # normals
            if "nx" in name_to_i:
                normals[i, 0] = float(row[name_to_i["nx"]])
                normals[i, 1] = float(row[name_to_i["ny"]]) if "ny" in name_to_i else 0.0
                normals[i, 2] = float(row[name_to_i["nz"]]) if "nz" in name_to_i else 0.0
            # colors
            if "red" in name_to_i:
                colors[i, 0] = float(row[name_to_i["red"]]) / 255.0
                colors[i, 1] = float(row[name_to_i["green"]]) / 255.0 if "green" in name_to_i else 0.0
                colors[i, 2] = float(row[name_to_i["blue"]]) / 255.0 if "blue" in name_to_i else 0.0

    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def fetchPly(path):
    if PlyData is not None:
        plydata = PlyData.read(path)
        vertices = plydata['vertex']
        positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
        if "nx" in vertices:
            normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
        else:
            normals = np.zeros((positions.shape[0], 3))
        # normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
        return BasicPointCloud(points=positions, colors=colors, normals=normals)

    # fallback
    return _fetch_ply_fallback_binary_le(path)

def storePly(path, xyz, rgb):
    if PlyElement is None:
        raise ModuleNotFoundError(
            "缺少依赖 plyfile，且当前路径需要写入PLY（storePly）。请安装 plyfile 或确保 points3D.ply 已存在。"
        )
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    # reading_dir_F = "language_feature" if language_feature == None else language_feature
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        # Support multiple transforms.json schemas:
        # - NeRF/Blender: has "camera_angle_x" (radians) and file_path usually without extension
        # - Nerfstudio: has "fl_x/fl_y/cx/cy/w/h" and file_path typically includes extension
        fovx = None
        fovy = None
        if "camera_angle_x" in contents:
            fovx = float(contents["camera_angle_x"])
        elif "fl_x" in contents:
            # Nerfstudio schema: use focal lengths to compute FoV
            fl_x = float(contents["fl_x"])
            fl_y = float(contents.get("fl_y", contents["fl_x"]))
            w = int(contents.get("w", 0))
            h = int(contents.get("h", 0))
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid nerfstudio transforms: missing/invalid w/h in {transformsfile}")
            fovx = focal2fov(fl_x, w)
            fovy = focal2fov(fl_y, h)
        else:
            raise ValueError(
                f"Unsupported transforms schema in {transformsfile}: expected 'camera_angle_x' or 'fl_x'."
            )

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            rel = frame["file_path"]
            # If file_path already contains an image extension, do not append `extension`.
            # This makes it compatible with nerfstudio exports that store "xxx.JPG".
            lower = rel.lower()
            rel_file = rel if lower.endswith((".png", ".jpg", ".jpeg", ".webp")) else (rel + extension)

            # Common layouts:
            # - NeRF/Blender: images live next to transforms (path/<file_path>.<ext>)
            # - This repo: images usually under path/images/
            cand1 = os.path.join(path, rel_file)
            cand2 = os.path.join(path, "images", rel_file)
            if os.path.exists(cand1):
                cam_name = cand1
            else:
                cam_name = cand2
            # cam_name_F = os.path.join(path, frame["file_path"] + "") # TODO: extension?
            
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = cam_name
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            # language_feature_path = os.path.join(path, cam_name_F)
            # language_feature_name = Path(cam_name_F).stem
            # language_feature = Image.open(language_feature_path) # TODO: data read

            # Robust RGB conversion:
            # - For typical JPEGs (no alpha), just convert to RGB.
            # - For PNGs with alpha/transparency, alpha-blend against chosen background.
            if (image.mode in ("RGBA", "LA")) or ("transparency" in image.info):
                rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0  # [H,W,4] in 0..1
                rgb = rgba[..., :3]
                a = rgba[..., 3:4]
                bg = (np.array([1.0, 1.0, 1.0], dtype=np.float32)
                      if white_background else
                      np.array([0.0, 0.0, 0.0], dtype=np.float32))
                out = rgb * a + bg[None, None, :] * (1.0 - a)
                out_u8 = np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                image = Image.fromarray(out_u8, mode="RGB")
            else:
                image = image.convert("RGB")

            # If only fovx is given (NeRF/Blender schema), derive fovy from aspect.
            if fovy is None:
                fovy_derived = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
                FovY = fovy_derived
                FovX = fovx
            else:
                # Nerfstudio schema provides both.
                FovY = fovy
                FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,  
                              image_path=image_path, 
                              image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readDL3DVCameras(path: str, images_folder: str = "images", cam_folder: str = "dense/cam"):
    """
    Read cameras from DL3DV format.

    Expected structure (relative to `path`):
    - dense/cam/*.npz : per-frame intrinsics + pose
        - keys: 'intrinsic' (3x3) and 'pose' (4x4, camera-to-world) are expected
          (fallback: 'intrinsics' for K)
    - images_folder/*.png|*.jpg : per-frame RGB, same stem as npz filename
      (we typically symlink `images` -> `dense/rgb` to match existing pipeline)
    """
    cam_infos = []

    cam_dir = os.path.join(path, cam_folder)
    img_dir = os.path.join(path, images_folder)

    if not os.path.isdir(cam_dir):
        raise FileNotFoundError(f"DL3DV cam directory not found: {cam_dir}")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"DL3DV image directory not found: {img_dir}")

    cam_files = sorted([f for f in os.listdir(cam_dir) if f.endswith(".npz")])

    for idx, cam_file in tqdm(list(enumerate(cam_files)), total=len(cam_files), desc="Reading DL3DV cameras"):
        stem = cam_file[:-4]  # e.g. frame_00001
        cam_file_path = os.path.join(cam_dir, cam_file)

        # Find corresponding image
        image_path = os.path.join(img_dir, stem + ".png")
        if not os.path.exists(image_path):
            image_path = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(image_path):
            print(f"[DL3DV] Warning: image not found for {cam_file}, skipping")
            continue

        cam_data = np.load(cam_file_path)

        # Intrinsics
        if "intrinsic" in cam_data:
            K = cam_data["intrinsic"]
        elif "intrinsics" in cam_data:
            K = cam_data["intrinsics"]
        else:
            raise ValueError(f"No intrinsics found in {cam_file_path}. Available keys: {list(cam_data.keys())}")

        fx = float(K[0, 0])
        fy = float(K[1, 1])

        # Image (load into memory, close file handle)
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        width, height = image.size

        FovX = focal2fov(fx, width)
        FovY = focal2fov(fy, height)

        # Extrinsics: pose is camera-to-world (C2W)
        if "pose" not in cam_data:
            raise ValueError(f"No pose found in {cam_file_path}. Available keys: {list(cam_data.keys())}")
        c2w = cam_data["pose"]
        if c2w.shape == (3, 4):
            c2w = np.vstack([c2w, np.array([0, 0, 0, 1.0], dtype=c2w.dtype)])

        w2c = np.linalg.inv(c2w)
        # R should be transposed for the format expected by this repo
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]

        cam_infos.append(CameraInfo(
            uid=idx,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=image,
            image_path=image_path,
            image_name=stem,
            width=width,
            height=height,
        ))

    return cam_infos


def readDL3DVSceneInfo(path: str, images: str, eval: bool, llffhold: int = 8):
    """
    Build SceneInfo for DL3DV scenes.

    - Cameras from dense/cam + <images> folder (usually `images` symlinked to dense/rgb)
    - Point cloud from:
        1) <path>/points3d.ply (preferred, often exists in dl3dv_merge)
        2) <path>/dense/pointcloud_da3.ply (fallback)
    """
    cam_infos = readDL3DVCameras(path, images_folder=("images" if images is None else images), cam_folder="dense/cam")
    cam_infos = sorted(cam_infos.copy(), key=lambda x: x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        alt = os.path.join(path, "dense", "pointcloud_da3.ply")
        if os.path.exists(alt):
            ply_path = alt
        else:
            alt = os.path.join(path, "input.ply")
            if os.path.exists(alt):
                ply_path = alt
            else:
                raise FileNotFoundError(f"DL3DV point cloud not found: {ply_path} (or {alt})")

    pcd = fetchPly(ply_path)

    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo,
    "DL3DV": readDL3DVSceneInfo,
}