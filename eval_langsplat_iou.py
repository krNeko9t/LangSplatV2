#!/usr/bin/env python3
"""
用 LangSplatV2（渲染语言特征 + OpenCLIP相关性 + 阈值分割）做 2D mask IoU 评估。

输入：
- GT JSON：类似 `0a7cc12c0e.json`（外层 list，每个元素含 {"scene":..., "items":[{image,label,mask_rle}, ...]}）
- 图像/相机：使用 `--source_path` 指向的场景数据
  - COLMAP：需含 sparse(/0) 与 images/
  - DL3DV：需含 dense/cam/*.npz 与 images/（通常 images 软链接到 dense/rgb）
- 权重：`output_pgsr/<prefix>_{1,2,3}/chkpnt{iter}.pth` 三个 level

输出：
- JSON 汇总（results + statistics）
- 可选：保存每张图每个label的 pred/gt/heatmap/overlay
"""

import argparse
import json
import logging
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = '/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/huggingface_cache'
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import pycocotools.mask as mask_utils

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos
from gaussian_renderer import render
from gaussian_renderer import GaussianModel
from eval.openclip_encoder import OpenCLIPNetwork
from utils.general_utils import safe_state
from utils.vq_utils import get_weights_and_indices

import mediapy as media
import matplotlib
import matplotlib.cm as cm


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def decode_rle_mask(rle_dict: Dict) -> np.ndarray:
    """解码COCO RLE格式的mask -> uint8(0/255)"""
    mask = mask_utils.decode(rle_dict).astype(bool)
    return mask.astype(np.uint8) * 255


def load_gt_masks(gt_json_path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """
    返回: {image_filename: {label: mask_uint8}}
    注：GT里 image 通常形如 'DSC05827.JPG'
    """
    with gt_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    gt_masks: Dict[str, Dict[str, np.ndarray]] = {}
    for scene_data in data:
        items = scene_data.get("items", [])
        for item in items:
            image_name = item.get("image", "")
            label = item.get("label", "")
            mask_rle = item.get("mask_rle", {})

            if not image_name or not label or not mask_rle:
                continue
            if label == "__background__":
                continue

            gt_masks.setdefault(image_name, {})
            try:
                gt_masks[image_name][label] = decode_rle_mask(mask_rle)
            except Exception as e:
                logging.warning(f"解码mask失败 {image_name}/{label}: {e}")
                continue

    return gt_masks


def compute_2d_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    m1 = (mask1 > 0)
    m2 = (mask2 > 0)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    x_min = float(x.min())
    x_max = float(x.max())
    return (x - x_min) / (x_max - x_min + 1e-10)


@torch.no_grad()
def render_language_feature_map_quick(
    gaussians: GaussianModel,
    view,
    pipeline,
    background: torch.Tensor,
    args,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    返回：
    - language_feature_map: [L, 512, H, W]
    - rendered_rgb: [3, H, W]
    """
    out = render(view, gaussians, pipeline, background, args)
    language_feature_weight_map = out["language_feature_weight_map"]  # [D, H, W]
    rendered_rgb = out["render"]

    D, H, W = language_feature_weight_map.shape
    if gaussians._language_feature_codebooks is None:
        raise ValueError("gaussians._language_feature_codebooks is None")
    L, K, C = gaussians._language_feature_codebooks.shape
    if D != L * K:
        raise ValueError(f"weight_map D={D} != L*K={L*K} (L={L},K={K})")
    if C != 512:
        raise ValueError(f"Unexpected codebook dim C={C}, expected 512")

    # [D,H,W] -> [L,K,H*W]
    wmap = language_feature_weight_map.view(L, K, H, W).reshape(L, K, H * W)
    codebooks = gaussians._language_feature_codebooks.permute(0, 2, 1).contiguous()  # [L,512,K]
    feat = torch.einsum("lck,lkn->lcn", codebooks, wmap).view(L, 512, H, W)
    feat = feat / (feat.norm(dim=1, keepdim=True) + 1e-10)
    return feat, rendered_rgb


@torch.no_grad()
def load_combined_gaussians_from_3levels(
    dataset: ModelParams,
    args,
    ckpt_dirs: List[Path],
    checkpoint_iter: int,
    topk: int,
) -> GaussianModel:
    """
    读取三个level的 checkpoint，组合成一个 `combined_gaussians`，用于 quick_render：
    - combined_gaussians._language_feature_codebooks: [3, K, 512]
    - combined_gaussians._language_feature_weights: [P, 3*topk]
    - combined_gaussians._language_feature_indices: [P, 3*topk] (float，与原仓库可视化脚本保持一致)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 先创建 combined_gaussians（只拿sh_degree）
    combined = GaussianModel(dataset.sh_degree)
    # 关键：先 restore 一次“几何高斯点”（xyz/opacity/scale/rot/SH 等）。
    # quick_render 只加速 language feature，但 render 仍需要几何点做栅格化；
    # 如果不 restore，combined._xyz 为空 => 点数为0 => 渲染结果为空/异常。
    base_ckpt_path = ckpt_dirs[0] / f"chkpnt{checkpoint_iter}.pth"
    if not base_ckpt_path.exists():
        checkpoint_iter = 10000
        base_ckpt_path = ckpt_dirs[0] / f"chkpnt{checkpoint_iter}.pth"
        if not base_ckpt_path.exists():
            raise FileNotFoundError(f"base checkpoint不存在: {base_ckpt_path}")
        # raise FileNotFoundError(f"base checkpoint不存在: {base_ckpt_path}")
    base_model_params, _ = torch.load(str(base_ckpt_path), map_location="cuda")
    combined.restore(base_model_params, args, mode="test")

    codebooks_list = []
    weights_list = []
    indices_list = []

    for level_idx, ckpt_dir in enumerate(ckpt_dirs):
        ckpt_path = ckpt_dir / f"chkpnt{checkpoint_iter}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint不存在: {ckpt_path}")

        gaussians = GaussianModel(dataset.sh_degree)
        model_params, _ = torch.load(str(ckpt_path), map_location="cuda")
        gaussians.restore(model_params, args, mode="test")

        if gaussians._language_feature_codebooks is None or gaussians._language_feature_logits is None:
            raise ValueError(f"level={level_idx} 缺少 language_feature_codebooks/logits")

        # 安全检查：三个level必须是同一套几何点（P一致），否则topk拼接会错位
        if gaussians.get_xyz.shape[0] != combined.get_xyz.shape[0]:
            raise ValueError(
                f"三个level点数不一致: base(P={combined.get_xyz.shape[0]}) vs "
                f"level{level_idx}(P={gaussians.get_xyz.shape[0]}), 无法按行拼接topk权重/索引"
            )

        # 期望每个level里 vq_layer_num=1，因此 codebooks形状一般是 [1,K,512]
        cb = gaussians._language_feature_codebooks
        if cb.ndim != 3:
            raise ValueError(f"Unexpected codebooks ndim={cb.ndim}, shape={tuple(cb.shape)}")
        _, K, C = cb.shape
        if C != 512:
            raise ValueError(f"Unexpected codebook dim C={C}, expected 512")

        codebooks_list.append(cb.view(-1, 512))  # [K,512]

        w, idx = get_weights_and_indices(gaussians._language_feature_logits, topk)  # [P,topk] float
        idx = idx + float(level_idx * K)  # 扁平索引偏移到 0..(3K-1)

        weights_list.append(w)
        indices_list.append(idx)

    # stack: [3,K,512]
    codebooks = torch.stack(codebooks_list, dim=0).to(device)
    weights = torch.cat(weights_list, dim=1).to(device)  # [P, 3*topk]
    indices = torch.cat(indices_list, dim=1).to(device)  # [P, 3*topk]

    combined._language_feature_codebooks = codebooks
    combined._language_feature_weights = weights
    # 与仓库脚本保持一致：indices 可能是 float，且历史实现会走一次 cpu->numpy->torch
    combined._language_feature_indices = torch.from_numpy(indices.detach().cpu().numpy()).to(weights.device)
    return combined


def build_view_lookup(views: List[object]) -> Dict[str, object]:
    """
    返回 {image_stem: view}
    其中 image_stem 是不带扩展名的文件名（如 'DSC05827'）
    """
    lookup = {}
    for v in views:
        if hasattr(v, "image_name"):
            lookup[str(v.image_name)] = v
    return lookup


def _resize_mask_nearest(mask: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """用PIL做最近邻resize，避免依赖opencv。mask为uint8(0/255)。"""
    if mask.shape[0] == target_h and mask.shape[1] == target_w:
        return mask
    pil = Image.fromarray(mask)
    pil = pil.resize((target_w, target_h), resample=Image.NEAREST)
    return np.array(pil, dtype=np.uint8)


def _save_mask_png(mask01: np.ndarray, path: Path):
    """mask01: 0/1 或 bool，保存为 0/255 PNG"""
    path.parent.mkdir(parents=True, exist_ok=True)
    m = (mask01.astype(np.uint8) * 255)
    Image.fromarray(m).save(str(path))


def _apply_turbo_colormap(heatmap01: np.ndarray) -> np.ndarray:
    """heatmap01: [H,W] 0..1 -> colored [H,W,3] float 0..1"""
    heat = np.clip(heatmap01, 0.0, 1.0)
    colored = cm.get_cmap("turbo")(heat)[..., :3]  # RGBA -> RGB
    return colored.astype(np.float32)


def save_visuals_for_label(
    out_dir: Path,
    rendered_rgb_np: np.ndarray,
    heatmap: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # rgb
    rgb_u8 = (np.clip(rendered_rgb_np, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(rgb_u8).save(str(out_dir / "render_rgb.png"))

    # heatmap colored
    heat_col = _apply_turbo_colormap(heatmap)  # float RGB
    Image.fromarray((np.clip(heat_col, 0, 1) * 255).astype(np.uint8)).save(str(out_dir / "heatmap.png"))

    # overlay
    alpha = 0.5
    overlay = rendered_rgb_np * (1 - alpha * heatmap[..., None]) + heat_col * (alpha * heatmap[..., None])
    Image.fromarray((np.clip(overlay, 0, 1) * 255).astype(np.uint8)).save(str(out_dir / "overlay.png"))

    _save_mask_png((pred_mask > 0), out_dir / "pred_mask.png")
    _save_mask_png((gt_mask > 0), out_dir / "gt_mask.png")


def main():
    parser = ArgumentParser(description="LangSplatV2 2D IoU评估（3-level output_pgsr）")

    # 复用仓库参数体系（便于读取 cfg_args）
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    # 推理参数（与 render 兼容）
    parser.add_argument("--include_feature", action="store_true", default=True)
    parser.add_argument("--quick_render", action="store_true", default=True)
    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--topk", type=int, default=4)

    # 评估参数
    parser.add_argument("--gt_json", type=str, required=True, help="GT JSON 路径（RLE masks）")
    parser.add_argument("--scene_id", type=str, required=True, help="场景ID（用于输出命名）")
    parser.add_argument("--ckpt_root", type=str, required=True, help="output_pgsr 根目录")
    parser.add_argument("--ckpt_prefix", type=str, default=None, help="ckpt目录前缀，如 0a7cc12c0e_0；默认 scene_id + '_0'")
    parser.add_argument("--checkpoint", type=int, default=10000, help="checkpoint迭代号，如 10000")
    parser.add_argument("--threshold", type=float, default=0.4, help="相关性阈值，生成mask")
    parser.add_argument("--minmax_norm", action="store_true", default=False, help="对相关性heatmap做min-max归一化再阈值")
    parser.add_argument("--output_dir", type=str, default="2d_iou_langsplat_outputs", help="输出目录")
    parser.add_argument("--save_visuals", action="store_true", default=False, help="是否保存可视化（每图每label）")
    parser.add_argument("--max_images", type=int, default=-1, help="最多评估多少张图（-1表示全部）")

    args = get_combined_args(parser)
    setup_logger()
    safe_state(args.quiet)

    if not torch.cuda.is_available():
        logging.error("当前环境没有检测到CUDA，LangSplat渲染需要GPU。")
        return

    gt_json_path = Path(args.gt_json)
    if not gt_json_path.exists():
        logging.error(f"GT JSON不存在: {gt_json_path}")
        return

    ckpt_root = Path(args.ckpt_root)
    if args.ckpt_prefix is None:
        args.ckpt_prefix = f"{args.scene_id}_0"

    ckpt_dirs = [ckpt_root / f"{args.ckpt_prefix}_{i}" for i in [1, 2, 3]]
    for d in ckpt_dirs:
        if not d.exists():
            logging.error(f"ckpt目录不存在: {d}")
            return

    # 载入GT
    gt_masks = load_gt_masks(gt_json_path)
    image_names = list(gt_masks.keys())
    if args.max_images is not None and args.max_images > 0:
        image_names = image_names[: args.max_images]
    logging.info(f"加载GT: {len(gt_masks)} 张图（本次评估 {len(image_names)} 张）")

    # 相机来自 source_path（COLMAP 或 DL3DV）
    dataset = model.extract(args)
    pipeline_params = pipeline.extract(args)
    dataset.model_path = str(ckpt_dirs[0])  # 仅用于读取 cfg_args（get_combined_args）

    # 与训练时 Scene 的逻辑保持一致：优先 Colmap，其次 DL3DV
    source_path = dataset.source_path
    if os.path.exists(os.path.join(source_path, "sparse")):
        scene_info = sceneLoadTypeCallbacks["Colmap"](source_path, dataset.images, dataset.eval)
        scene_type = "Colmap"
    elif os.path.exists(os.path.join(source_path, "dense", "cam")):
        scene_info = sceneLoadTypeCallbacks["DL3DV"](source_path, dataset.images, dataset.eval)
        scene_type = "DL3DV"
    else:
        logging.error(
            f"无法识别 source_path 场景格式（未找到 sparse/ 或 dense/cam）：{source_path}"
        )
        return

    logging.info(f"场景类型: {scene_type}")
    views = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    view_lookup = build_view_lookup(views)
    logging.info(f"相机加载完成，训练视角数: {len(view_lookup)}")

    # 准备 OpenCLIP
    device = torch.device("cuda")
    clip_model = OpenCLIPNetwork(device)

    # 组合3-level Gaussians
    combined_gaussians = load_combined_gaussians_from_3levels(
        dataset=dataset,
        args=args,
        ckpt_dirs=ckpt_dirs,
        checkpoint_iter=int(args.checkpoint),
        topk=int(args.topk),
    )

    # 背景色
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # 输出目录
    out_root = Path(args.output_dir) / args.scene_id
    out_root.mkdir(parents=True, exist_ok=True)

    results = []

    for image_name in tqdm(image_names, desc="评估图像"):
        stem = Path(image_name).stem
        view = view_lookup.get(stem, None)
        if view is None:
            logging.warning(f"找不到对应相机视角: image={image_name} (stem={stem})")
            continue

        gt_label_masks = gt_masks[image_name]
        labels = list(gt_label_masks.keys())
        if not labels:
            continue

        # 一次性渲染语言特征（3 levels）
        feat_map, rendered_rgb = render_language_feature_map_quick(
            combined_gaussians, view, pipeline_params, background, args
        )  # [3,512,H,W], [3,H,W]

        # 一次性算该图所有label的相关性
        clip_model.set_positives(labels)
        sem_map = feat_map.permute(0, 2, 3, 1).contiguous()  # [3,H,W,512]
        relev_map = clip_model.get_max_across_quick(sem_map)  # [3, P, H, W]

        rendered_rgb_np = rendered_rgb.permute(1, 2, 0).detach().cpu().numpy()
        rendered_rgb_np = np.clip(rendered_rgb_np, 0.0, 1.0)

        for p, label in enumerate(labels):
            gt_mask = gt_label_masks[label]

            # per-label 选最佳level
            per_level = relev_map[:, p, :, :]  # [3,H,W]
            level_scores = per_level.amax(dim=(1, 2))  # [3]
            best_level = int(torch.argmax(level_scores).item())

            heatmap = per_level[best_level].detach().cpu().numpy()
            if args.minmax_norm:
                heatmap = _minmax_norm(heatmap)
            heatmap = np.clip(heatmap, 0.0, 1.0)

            pred_mask = (heatmap > float(args.threshold)).astype(np.uint8) * 255

            # resize保护（一般不需要）
            if pred_mask.shape[:2] != gt_mask.shape[:2]:
                pred_mask = _resize_mask_nearest(pred_mask, gt_mask.shape[0], gt_mask.shape[1])

            iou = compute_2d_iou(pred_mask, gt_mask)
            results.append(
                {
                    "image": image_name,
                    "label": label,
                    "iou": float(iou),
                    "best_level": best_level,
                    "max_relevance": float(level_scores[best_level].item()),
                    "pred_mask_area": int(np.sum(pred_mask > 0)),
                    "gt_mask_area": int(np.sum(gt_mask > 0)),
                    "note": "computed",
                }
            )

            if args.save_visuals:
                save_dir = out_root / "visuals" / stem / label.replace("/", "_")
                save_visuals_for_label(
                    save_dir,
                    rendered_rgb_np=rendered_rgb_np,
                    heatmap=heatmap,
                    pred_mask=pred_mask,
                    gt_mask=gt_mask,
                )

    # 统计
    output_json = out_root / f"{args.scene_id}_2d_iou_langsplat.json"
    if not results:
        with output_json.open("w", encoding="utf-8") as f:
            json.dump({"statistics": {}, "results": []}, f, indent=2, ensure_ascii=False)
        logging.info(f"无结果，已保存空文件: {output_json}")
        return

    ious = [r["iou"] for r in results]
    per_image_stats: Dict[str, List[float]] = {}
    per_label_stats: Dict[str, List[float]] = {}
    for r in results:
        per_image_stats.setdefault(r["image"], []).append(r["iou"])
        per_label_stats.setdefault(r["label"], []).append(r["iou"])

    per_image_means = {k: float(np.mean(v)) for k, v in per_image_stats.items()}
    per_label_means = {k: float(np.mean(v)) for k, v in per_label_stats.items()}

    stats = {
        "total_count": int(len(results)),
        "total_images": int(len(per_image_stats)),
        "total_labels": int(len(per_label_stats)),
        "overall_mean_iou": float(np.mean(ious)),
        "overall_median_iou": float(np.median(ious)),
        "overall_min_iou": float(np.min(ious)),
        "overall_max_iou": float(np.max(ious)),
        "per_image_mean_iou": float(np.mean(list(per_image_means.values()))) if per_image_means else 0.0,
        "per_label_mean_iou": float(np.mean(list(per_label_means.values()))) if per_label_means else 0.0,
        "per_image_stats": per_image_means,
        "per_label_stats": per_label_means,
    }

    with output_json.open("w", encoding="utf-8") as f:
        json.dump({"statistics": stats, "results": results}, f, indent=2, ensure_ascii=False)

    logging.info(f"完成：overall_mean_iou={stats['overall_mean_iou']:.4f}，保存到 {output_json}")


if __name__ == "__main__":
    main()

