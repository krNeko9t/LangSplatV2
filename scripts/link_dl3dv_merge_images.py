#!/usr/bin/env python3
"""
批量为 DL3DV merge 数据创建图像软链接。

目标：对 <root>/<scene_id>/dense/rgb 做软链接：
  - <root>/<scene_id>/images -> dense/rgb

可选：清理历史遗留的 `Images` 软链接（仅当它是软链接时删除），避免大小写混用。

默认不会覆盖真实目录/文件；若目标已存在且不是期望的软链接，会打印 warning 并跳过。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass
class Stats:
    scanned: int = 0
    has_dense_rgb: int = 0
    created_images: int = 0
    created_images_lower: int = 0
    skipped_ok: int = 0
    skipped_conflict: int = 0
    errors: int = 0


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _ensure_symlink(link_path: str, target: str, *, allow_replace_symlink: bool) -> str:
    """
    确保 link_path 是一个指向 target 的软链接（target 按照 link 所在目录的相对路径解释）。
    返回状态字符串：created / ok / conflict
    """
    if not os.path.lexists(link_path):
        os.symlink(target, link_path)
        return "created"

    # 已存在（可能是 broken symlink、正常文件、目录等）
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
        default="/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/dl3dv_merge",
        help="dl3dv_merge 根目录（包含多个 scene 子目录）",
    )
    parser.add_argument(
        "--images_folder",
        type=str,
        default="dense/rgb",
        help="相对 scene 目录的图片文件夹路径（默认 dense/rgb）",
    )
    parser.add_argument(
        "--link_name",
        type=str,
        default="images",
        help="要创建的软链接名称（默认 images；用于兼容 preprocess.py）",
    )
    parser.add_argument(
        "--cleanup_capitalized",
        action="store_true",
        default=True,
        help="清理历史遗留的 `Images` 软链接（默认开启；只删软链接，不动真实目录）",
    )
    parser.add_argument(
        "--no_cleanup_capitalized",
        action="store_true",
        help="不清理 `Images` 软链接（覆盖默认行为）",
    )
    parser.add_argument(
        "--replace_wrong_symlink",
        action="store_true",
        default=False,
        help="若已存在但指向不同目标的软链接，是否允许替换（默认不替换）",
    )
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    images_rel = args.images_folder.strip("/").replace("\\", "/")
    link_name = args.link_name
    cleanup_cap = bool(args.cleanup_capitalized) and (not bool(args.no_cleanup_capitalized))

    st = Stats()

    if not os.path.isdir(root):
        raise SystemExit(f"[Error] root 不存在或不是目录: {root}")

    for name in sorted(os.listdir(root)):
        scene_dir = os.path.join(root, name)
        if not os.path.isdir(scene_dir):
            continue
        st.scanned += 1

        dense_rgb = os.path.join(scene_dir, images_rel)
        if not os.path.isdir(dense_rgb):
            continue
        st.has_dense_rgb += 1

        # 可选清理：删除 scene_dir/Images 软链接（仅限软链接）
        if cleanup_cap:
            cap_link = os.path.join(scene_dir, "Images")
            try:
                if os.path.islink(cap_link):
                    os.unlink(cap_link)
            except Exception as e:
                st.errors += 1
                print(f"[Error] {name}: 清理 {cap_link} 失败: {repr(e)}")

        images_link = os.path.join(scene_dir, link_name)
        try:
            status = _ensure_symlink(
                images_link,
                images_rel,  # 相对链接
                allow_replace_symlink=bool(args.replace_wrong_symlink),
            )
            if status == "created":
                st.created_images += 1
            elif status == "ok":
                st.skipped_ok += 1
            else:
                st.skipped_conflict += 1
                print(f"[Warn] {name}: 已存在且不是期望软链接，跳过: {images_link}")
        except Exception as e:
            st.errors += 1
            print(f"[Error] {name}: 创建 {images_link} 失败: {repr(e)}")
            continue

    print("\n=== link_dl3dv_merge_images summary ===")
    print(f"root: {root}")
    print(f"scenes scanned: {st.scanned}")
    print(f"scenes with {images_rel}: {st.has_dense_rgb}")
    print(f"created {link_name}: {st.created_images}")
    print(f"skipped ok: {st.skipped_ok}")
    print(f"skipped conflict: {st.skipped_conflict}")
    print(f"errors: {st.errors}")
    return 0 if st.errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

