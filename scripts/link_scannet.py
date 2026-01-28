#!/usr/bin/env python3
"""
批量为 ScanNet(-like) 数据创建软链接，使其兼容本项目默认目录结构。

目标：对 <root>/<scene_id>/ 创建：
  - <scene_id>/dense/cam  -> ../cam   (或 cam_dir_name)
  - <scene_id>/images     -> color    (或 color_dir_name；兼容 preprocess.py 默认读取 images/)

默认不会覆盖真实目录/文件；若目标已存在且不是期望的软链接，会打印 warning 并跳过。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass
class Stats:
    scanned: int = 0
    has_cam: int = 0
    has_color: int = 0
    created_dense_cam: int = 0
    created_images: int = 0
    skipped_ok: int = 0
    skipped_conflict: int = 0
    errors: int = 0


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _ensure_symlink(link_path: str, target: str, *, allow_replace_symlink: bool) -> str:
    """
    确保 link_path 是一个指向 target 的软链接（target 按照 link 所在目录的相对路径解释）。
    返回状态字符串：created / ok / conflict
    """
    if not os.path.lexists(link_path):
        os.symlink(target, link_path)
        return "created"

    if os.path.islink(link_path):
        cur = os.readlink(link_path)
        if cur == target:
            return "ok"
        if allow_replace_symlink:
            os.unlink(link_path)
            os.symlink(target, link_path)
            return "created"
        return "conflict"

    # 非 symlink 的真实文件/目录：不覆盖
    return "conflict"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        default="/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/scannet_datas/scannet_pgsr_eval",
        help="ScanNet 根目录（包含多个 scene 子目录）",
    )
    parser.add_argument(
        "--cam_dir_name",
        type=str,
        default="cam",
        help="相对 scene 目录的相机目录名（默认 cam）",
    )
    parser.add_argument(
        "--color_dir_name",
        type=str,
        default="color",
        help="相对 scene 目录的图像目录名（默认 color）",
    )
    parser.add_argument(
        "--replace_wrong_symlink",
        action="store_true",
        default=False,
        help="若已存在但指向不同目标的软链接，是否允许替换（默认不替换）",
    )
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    cam_name = args.cam_dir_name.strip("/").replace("\\", "/")
    color_name = args.color_dir_name.strip("/").replace("\\", "/")

    st = Stats()

    if not os.path.isdir(root):
        raise SystemExit(f"[Error] root 不存在或不是目录: {root}")

    for name in sorted(os.listdir(root)):
        scene_dir = os.path.join(root, name)
        if not os.path.isdir(scene_dir):
            continue
        st.scanned += 1

        cam_dir = os.path.join(scene_dir, cam_name)
        color_dir = os.path.join(scene_dir, color_name)

        if os.path.isdir(cam_dir):
            st.has_cam += 1
        if os.path.isdir(color_dir):
            st.has_color += 1

        # 只对同时存在 cam 和 color 的场景做链接
        if (not os.path.isdir(cam_dir)) or (not os.path.isdir(color_dir)):
            continue

        # 1) dense/cam -> ../cam （相对 dense/）
        dense_dir = os.path.join(scene_dir, "dense")
        _ensure_dir(dense_dir)
        dense_cam_link = os.path.join(dense_dir, "cam")
        dense_cam_target = os.path.join("..", cam_name)
        try:
            status = _ensure_symlink(
                dense_cam_link,
                dense_cam_target,
                allow_replace_symlink=bool(args.replace_wrong_symlink),
            )
            if status == "created":
                st.created_dense_cam += 1
            elif status == "ok":
                st.skipped_ok += 1
            else:
                st.skipped_conflict += 1
                print(f"[Warn] {name}: 已存在且不是期望软链接，跳过: {dense_cam_link}")
        except Exception as e:
            st.errors += 1
            print(f"[Error] {name}: 创建 {dense_cam_link} 失败: {repr(e)}")
            continue

        # 2) images -> color （相对 scene/）
        images_link = os.path.join(scene_dir, "images")
        images_target = color_name
        try:
            status2 = _ensure_symlink(
                images_link,
                images_target,
                allow_replace_symlink=bool(args.replace_wrong_symlink),
            )
            if status2 == "created":
                st.created_images += 1
            elif status2 == "ok":
                st.skipped_ok += 1
            else:
                st.skipped_conflict += 1
                print(f"[Warn] {name}: 已存在且不是期望软链接，跳过: {images_link}")
        except Exception as e:
            st.errors += 1
            print(f"[Error] {name}: 创建 {images_link} 失败: {repr(e)}")

    print("\n=== link_scannet summary ===")
    print(f"root: {root}")
    print(f"scenes scanned: {st.scanned}")
    print(f"scenes with {cam_name}: {st.has_cam}")
    print(f"scenes with {color_name}: {st.has_color}")
    print(f"created dense/cam: {st.created_dense_cam}")
    print(f"created images: {st.created_images}")
    print(f"skipped ok: {st.skipped_ok}")
    print(f"skipped conflict: {st.skipped_conflict}")
    print(f"errors: {st.errors}")
    return 0 if st.errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

