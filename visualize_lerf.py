#!/usr/bin/env python
"""
可视化脚本（LangSplatV2 / LERF / GT驱动模式）

支持两种模式：
1) 手动 query 模式（兼容原脚本）：
    python visualize_lerf.py \
        -s ../../data/lerf_ovs/teatime \
        --dataset_name teatime \
        --index 0 \
        --ckpt_root_path output \
        --output_dir visualize_result \
        --checkpoint 10000 \
        --query "teapot" \
        --view_idx 0 \
        --include_feature

2) GT 驱动模式（复用 eval_langsplat_iou.py 的 GT JSON 格式，自动提取每张图的 query(label)）：
   - 默认只输出 similarity.png 和 mask.png
   - 输出目录结构：<output_dir>/<dataset_name>_<index>/<image_stem>/<query>/(similarity.png, mask.png, ...)

    python visualize_lerf.py \
        -s /path/to/scene \
        --dataset_name 0a7cc12c0e \
        --index 0 \
        --ckpt_root_path output \
        --output_dir vis_spp_pgsr \
        --checkpoint 10000 \
        --gt_json /path/to/0a7cc12c0e.json \
        --view_image_names DSC05827.JPG DSC05830.JPG \
        --mask_thresh 0.4 \
        --save_rgb --save_heatmap --save_overlay
"""
import sklearn
import numpy as np
import torch
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = '/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/huggingface_cache'
import random
from tqdm import tqdm
import time
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from PIL import Image

from eval.openclip_encoder import OpenCLIPNetwork
from scene import Scene
import eval.colormaps as colormaps
import sys
sys.path.append("eval")
from eval.utils import colormap_saving, vis_mask_save
from utils.vq_utils import get_weights_and_indices

import torch.nn.functional as F


def render_language_feature_map_quick(gaussians:GaussianModel, view, pipeline, background, args):
    """快速渲染语言特征图"""
    with torch.no_grad():
        output = render(view, gaussians, pipeline, background, args)
        language_feature_weight_map = output['language_feature_weight_map']
        rendered_rgb = output['render']  # RGB渲染结果
        D, H, W = language_feature_weight_map.shape
        language_feature_weight_map = language_feature_weight_map.view(3, 64, H, W).view(3, 64, H*W)
        language_codebooks = gaussians._language_feature_codebooks.permute(0, 2, 1)
        language_feature_map = torch.einsum('ldk,lkn->ldn', language_codebooks, language_feature_weight_map).view(3, 512, H, W)
        language_feature_map = language_feature_map / (language_feature_map.norm(dim=1, keepdim=True) + 1e-10)

    return language_feature_map, rendered_rgb


def _safe_dirname(name: str) -> str:
    # 用于 query 目录名：避免出现路径分隔符或奇怪字符
    s = str(name).strip()
    s = s.replace("/", "_").replace("\\", "_")
    s = s.replace(" ", "_")
    return s


def _save_gray01_png(gray01: np.ndarray, path: Path):
    """gray01: [H,W] float in 0..1 -> uint8 PNG"""
    path.parent.mkdir(exist_ok=True, parents=True)
    g = np.clip(gray01, 0.0, 1.0)
    u8 = (g * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save(str(path))


def _save_rgb01_png(rgb01: np.ndarray, path: Path):
    """rgb01: [H,W,3] float in 0..1 -> uint8 PNG"""
    path.parent.mkdir(exist_ok=True, parents=True)
    u8 = (np.clip(rgb01, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save(str(path))


def _apply_turbo(gray01: np.ndarray) -> np.ndarray:
    """gray01: [H,W] 0..1 -> colored [H,W,3] float 0..1"""
    return plt.cm.turbo(np.clip(gray01, 0.0, 1.0))[..., :3].astype(np.float32)


def visualize_single_query(
    dataset: ModelParams, 
    pipeline: PipelineParams, 
    args,
    query_text: str,
    view_idx: int = 0
):
    """可视化单个文本查询的结果"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建输出目录
    output_path = Path(args.output_path)
    query_output_dir = output_path / query_text / f"view_{view_idx:05d}"
    query_output_dir.mkdir(exist_ok=True, parents=True)
    
    # 初始化CLIP模型
    clip_model = OpenCLIPNetwork(device)
    clip_model.set_positives([query_text])
    
    # 加载场景和视图
    combined_gaussians = GaussianModel(dataset.sh_degree)
    dataset.model_path = args.ckpt_paths[0]
    scene = Scene(dataset, combined_gaussians, shuffle=False)
    views = scene.getTrainCameras()
    
    if view_idx >= len(views):
        print(f"警告: view_idx {view_idx} 超出范围，使用最后一个视图")
        view_idx = len(views) - 1
    
    view = views[view_idx]
    
    # 加载checkpoint
    checkpoint = os.path.join(args.ckpt_paths[0], f'chkpnt{args.checkpoint}.pth')
    (model_params, first_iter) = torch.load(checkpoint)
    combined_gaussians.restore(model_params, args, mode='test')
    
    # 组合3个level的codebooks
    language_feature_weights = []
    language_feature_indices = []
    language_feature_codebooks = []
    
    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    for level_idx in range(3):
        gaussians = GaussianModel(dataset.sh_degree)
        checkpoint = os.path.join(args.ckpt_paths[level_idx], f'chkpnt{args.checkpoint}.pth')
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, args, mode='test')
        language_feature_codebooks.append(gaussians._language_feature_codebooks.view(-1, 512))
        weights, indices = get_weights_and_indices(gaussians._language_feature_logits, 4)
        language_feature_weights.append(weights)
        language_feature_indices.append(indices + int(level_idx * gaussians._language_feature_codebooks.shape[1]))
    
    language_feature_codebooks = torch.stack(language_feature_codebooks, dim=0)
    language_feature_weights = torch.cat(language_feature_weights, dim=1)
    language_feature_indices = torch.cat(language_feature_indices, dim=1)
    combined_gaussians._language_feature_codebooks = language_feature_codebooks
    combined_gaussians._language_feature_weights = language_feature_weights
    combined_gaussians._language_feature_indices = torch.from_numpy(language_feature_indices.detach().cpu().numpy()).to(combined_gaussians._language_feature_weights.device)
    
    # 渲染语言特征图
    print(f"正在渲染视图 {view_idx} 的查询: '{query_text}'...")
    language_feature_image, rendered_rgb = render_language_feature_map_quick(
        combined_gaussians, view, pipeline, background, args
    )
    
    # 计算相关性热力图
    language_feature_image = language_feature_image.permute(0, 2, 3, 1)  # [3, H, W, 512]
    
    # 使用CLIP模型计算相关性
    relev_map = clip_model.get_max_across_quick(language_feature_image)  # [3, 1, H, W]
    
    # 选择最佳level（使用最大值）
    best_level = torch.argmax(relev_map.max(dim=2).values.max(dim=2).values).item()
    relev_heatmap = relev_map[best_level, 0].cpu().numpy()  # [H, W]
    
    # 归一化热力图
    relev_heatmap = (relev_heatmap - relev_heatmap.min()) / (relev_heatmap.max() - relev_heatmap.min() + 1e-10)
    
    # 转换为numpy
    rendered_rgb_np = rendered_rgb.permute(1, 2, 0).cpu().numpy()
    rendered_rgb_np = np.clip(rendered_rgb_np, 0, 1)
    
    # 保存RGB图像
    rgb_path = query_output_dir / "rgb.png"
    plt.imsave(rgb_path, rendered_rgb_np)
    print(f"已保存RGB图像到: {rgb_path}")
    
    # 保存热力图
    colormap_options = colormaps.ColormapOptions(
        colormap="turbo",
        normalize=False,
        colormap_min=0.0,
        colormap_max=1.0,
    )
    heatmap_tensor = torch.from_numpy(relev_heatmap).unsqueeze(-1).cpu()  # [H, W, 1]
    heatmap_path = query_output_dir / "heatmap.png"
    colormap_saving(heatmap_tensor, colormap_options, heatmap_path)
    print(f"已保存热力图到: {heatmap_path}")
    
    # 保存叠加图像（RGB + 热力图）
    overlay = rendered_rgb_np.copy()
    heatmap_colored = plt.cm.turbo(relev_heatmap)[..., :3]
    alpha = 0.5
    overlay = overlay * (1 - alpha * relev_heatmap[..., None]) + heatmap_colored * (alpha * relev_heatmap[..., None])
    overlay_path = query_output_dir / "overlay.png"
    plt.imsave(overlay_path, np.clip(overlay, 0, 1))
    print(f"已保存叠加图像到: {overlay_path}")
    
    # 生成二值化mask（阈值分割）
    threshold = 0.4
    mask = (relev_heatmap > threshold).astype(np.uint8)
    mask_path = query_output_dir / "mask.png"
    vis_mask_save(mask, mask_path)
    print(f"已保存分割mask到: {mask_path}")
    
    # 保存带mask的叠加图像
    mask_overlay = rendered_rgb_np.copy()
    mask_rgb = np.zeros_like(rendered_rgb_np)
    mask_rgb[mask == 1] = [1.0, 0.0, 0.0]  # 红色mask
    mask_overlay = mask_overlay * 0.7 + mask_rgb * 0.3
    mask_overlay_path = query_output_dir / "mask_overlay.png"
    plt.imsave(mask_overlay_path, np.clip(mask_overlay, 0, 1))
    print(f"已保存mask叠加图像到: {mask_overlay_path}")
    
    print(f"可视化完成！最佳level: {best_level}, 最大相关性: {relev_map[best_level, 0].max().item():.4f}")
    
    return {
        'rgb': rendered_rgb_np,
        'heatmap': relev_heatmap,
        'mask': mask,
        'best_level': best_level,
        'max_relevance': relev_map[best_level, 0].max().item()
    }


@torch.no_grad()
def visualize_from_gt_json(
    dataset: ModelParams,
    pipeline: PipelineParams,
    args,
):
    """
    GT 驱动模式：
    - 复用 eval_langsplat_iou.py 的 GT JSON（RLE masks）读取：按 image 聚合 label(query)
    - 按 image name 选择 view（Camera.image_name = stem）
    - 输出：<output_path>/<image_stem>/<query>/(similarity.png, mask.png, [rgb|heatmap|overlay])
    """
    # 复用 eval_langsplat_iou.py 中的 GT 解析函数（该文件在 import 时不会执行 main）
    from eval_langsplat_iou import load_gt_masks  # pylint: disable=import-outside-toplevel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("当前环境未检测到 CUDA，渲染需要 GPU。")

    gt_json_path = Path(args.gt_json)
    gt_masks = load_gt_masks(gt_json_path)  # {image_filename: {label: mask_uint8}}
    if not gt_masks:
        raise ValueError(f"GT JSON 为空或无法解析：{gt_json_path}")

    # 仅加载一次场景/相机
    combined_gaussians = GaussianModel(dataset.sh_degree)
    dataset.model_path = args.ckpt_paths[0]
    scene = Scene(dataset, combined_gaussians, shuffle=False)
    views = scene.getTrainCameras()
    view_lookup = {str(v.image_name): v for v in views if hasattr(v, "image_name")}

    # 过滤要处理的 image（按 view_image_names 或 max_images）
    gt_image_names = list(gt_masks.keys())
    if args.view_image_names is not None and len(args.view_image_names) > 0:
        wanted_stems = {Path(x).stem for x in args.view_image_names}
        filtered = []
        for img_name in gt_image_names:
            if Path(img_name).stem in wanted_stems:
                filtered.append(img_name)
        gt_image_names = filtered
    if args.max_images is not None and args.max_images > 0:
        gt_image_names = gt_image_names[: args.max_images]

    if len(gt_image_names) == 0:
        raise ValueError("没有匹配到任何需要可视化的图像（检查 --view_image_names / --max_images / GT JSON 内容）。")

    # 组合 3 个 level 的 codebooks/weights/indices（与原脚本一致，但 topk 由参数控制）
    language_feature_weights = []
    language_feature_indices = []
    language_feature_codebooks = []

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    for level_idx in range(3):
        gaussians = GaussianModel(dataset.sh_degree)
        checkpoint = os.path.join(args.ckpt_paths[level_idx], f"chkpnt{args.checkpoint}.pth")
        (model_params, _first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, args, mode="test")
        language_feature_codebooks.append(gaussians._language_feature_codebooks.view(-1, 512))
        weights, indices = get_weights_and_indices(gaussians._language_feature_logits, int(args.topk))
        language_feature_weights.append(weights)
        # indices 偏移到 0..(3K-1)
        language_feature_indices.append(indices + int(level_idx * gaussians._language_feature_codebooks.shape[1]))

    language_feature_codebooks = torch.stack(language_feature_codebooks, dim=0)
    language_feature_weights = torch.cat(language_feature_weights, dim=1)
    language_feature_indices = torch.cat(language_feature_indices, dim=1)
    combined_gaussians._language_feature_codebooks = language_feature_codebooks
    combined_gaussians._language_feature_weights = language_feature_weights
    combined_gaussians._language_feature_indices = torch.from_numpy(
        language_feature_indices.detach().cpu().numpy()
    ).to(combined_gaussians._language_feature_weights.device)

    # restore 一次几何（render 仍需要 xyz 等）
    base_ckpt = os.path.join(args.ckpt_paths[0], f"chkpnt{args.checkpoint}.pth")
    (base_model_params, _first_iter) = torch.load(base_ckpt)
    combined_gaussians.restore(base_model_params, args, mode="test")

    # OpenCLIP
    clip_model = OpenCLIPNetwork(device)

    output_path = Path(args.output_path)
    output_path.mkdir(exist_ok=True, parents=True)

    for img_name in tqdm(gt_image_names, desc="GT可视化"):
        img_stem = Path(img_name).stem
        view = view_lookup.get(img_stem, None)
        if view is None:
            print(f"警告: 找不到对应相机视角 image={img_name} (stem={img_stem})，跳过")
            continue

        labels = list(gt_masks[img_name].keys())
        if len(labels) == 0:
            continue

        clip_model.set_positives(labels)

        # 一次渲染得到 3-level feat + rgb
        feat_map, rendered_rgb = render_language_feature_map_quick(
            combined_gaussians, view, pipeline, background, args
        )  # feat: [3,512,H,W], rgb: [3,H,W]

        sem_map = feat_map.permute(0, 2, 3, 1).contiguous()  # [3,H,W,512]
        relev_map = clip_model.get_max_across_quick(sem_map)  # [3,P,H,W] in 0..1

        rendered_rgb_np = rendered_rgb.permute(1, 2, 0).detach().cpu().numpy()
        rendered_rgb_np = np.clip(rendered_rgb_np, 0.0, 1.0)

        for p, label in enumerate(labels):
            query_dir = output_path / img_stem / _safe_dirname(label)
            query_dir.mkdir(exist_ok=True, parents=True)

            per_level = relev_map[:, p, :, :]  # [3,H,W]
            level_scores = per_level.amax(dim=(1, 2))  # [3]
            best_level = int(torch.argmax(level_scores).item())

            similarity = per_level[best_level].detach().cpu().numpy().astype(np.float32)  # 0..1
            similarity = np.clip(similarity, 0.0, 1.0)

            # 默认：只输出 similarity + mask
            if args.save_similarity:
                _save_gray01_png(similarity, query_dir / "similarity.png")

            if args.save_mask:
                mask01 = (similarity > float(args.mask_thresh)).astype(np.uint8)
                # 复用现有可视化工具（会保存为图片）
                vis_mask_save(mask01, query_dir / "mask.png")

            if args.save_rgb:
                _save_rgb01_png(rendered_rgb_np, query_dir / "rgb.png")

            if args.save_heatmap or args.save_overlay:
                heat_col = _apply_turbo(similarity)  # float [H,W,3]

            if args.save_heatmap:
                _save_rgb01_png(heat_col, query_dir / "heatmap.png")

            if args.save_overlay:
                alpha = float(args.overlay_alpha)
                overlay = rendered_rgb_np * (1 - alpha * similarity[..., None]) + heat_col * (alpha * similarity[..., None])
                _save_rgb01_png(np.clip(overlay, 0.0, 1.0), query_dir / "overlay.png")


def visualize_multiple_queries(
    dataset: ModelParams, 
    pipeline: PipelineParams, 
    args,
    query_texts: list,
    view_indices: list = None
):
    """可视化多个文本查询的结果"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载场景以获取视图数量
    combined_gaussians = GaussianModel(dataset.sh_degree)
    dataset.model_path = args.ckpt_paths[0]
    scene = Scene(dataset, combined_gaussians, shuffle=False)
    views = scene.getTrainCameras()
    
    if view_indices is None:
        view_indices = list(range(min(10, len(views))))  # 默认可视化前10个视图
    
    print(f"将可视化 {len(query_texts)} 个查询，{len(view_indices)} 个视图")
    
    for query_text in query_texts:
        print(f"\n处理查询: '{query_text}'")
        for view_idx in tqdm(view_indices, desc=f"查询 '{query_text}'"):
            try:
                visualize_single_query(
                    dataset, pipeline, args, 
                    query_text, view_idx
                )
            except Exception as e:
                print(f"错误: 处理查询 '{query_text}' 视图 {view_idx} 时出错: {e}")
                continue


def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    seed_num = 42
    seed_everything(seed_num)
    
    # 设置命令行参数
    parser = ArgumentParser(description="可视化脚本参数")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    
    # 高斯模型参数
    parser.add_argument("--ckpt_root_path", default='output', type=str)
    parser.add_argument("--include_feature", action="store_true")
    parser.add_argument("--quick_render", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    
    # 可视化参数
    parser.add_argument("--dataset_name", type=str, default=None, help="数据集名称，如 'teatime'")
    parser.add_argument("--index", type=str, default=None, help="模型索引，如 '0'")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    parser.add_argument("--checkpoint", type=int, default=10000, help="checkpoint迭代次数")
    parser.add_argument("--topk", type=int, default=4, help="组合3-level时每个level取topk个codebook（默认4）")
    
    # 查询参数
    parser.add_argument("--query", type=str, default=None, help="单个查询文本，如 'teapot'")
    parser.add_argument("--queries", type=str, nargs="+", default=None, help="多个查询文本，如 --queries teapot book cup")
    parser.add_argument("--view_idx", type=int, default=0, help="视图索引")
    parser.add_argument("--view_indices", type=int, nargs="+", default=None, help="多个视图索引")

    # GT驱动模式参数（复用 eval_langsplat_iou.py 的 GT JSON 格式）
    parser.add_argument("--gt_json", type=str, default=None, help="GT JSON 路径（RLE masks），提供后启用GT驱动模式")
    parser.add_argument("--view_image_names", type=str, nargs="+", default=None, help="仅可视化这些视角（按图片名，支持带扩展名）")
    parser.add_argument("--max_images", type=int, default=-1, help="最多处理多少张图（-1表示全部）")
    parser.add_argument("--mask_thresh", type=float, default=0.4, help="similarity阈值，生成mask（默认0.4）")
    parser.add_argument("--overlay_alpha", type=float, default=0.5, help="overlay透明度（默认0.5）")

    # 输出开关：默认只输出 similarity + mask
    parser.add_argument("--save_similarity", action="store_true", default=True, help="保存 similarity.png（默认开）")
    parser.add_argument("--no_save_similarity", action="store_true", default=False, help="关闭 similarity.png 保存")
    parser.add_argument("--save_mask", action="store_true", default=True, help="保存 mask.png（默认开）")
    parser.add_argument("--no_save_mask", action="store_true", default=False, help="关闭 mask.png 保存")
    parser.add_argument("--save_rgb", action="store_true", default=False, help="保存 rgb.png（默认关）")
    parser.add_argument("--save_heatmap", action="store_true", default=False, help="保存 heatmap.png（turbo伪彩色，默认关）")
    parser.add_argument("--save_overlay", action="store_true", default=False, help="保存 overlay.png（默认关）")
    
    args = get_combined_args(parser)

    # 处理“关闭默认输出”的否定开关
    if getattr(args, "no_save_similarity", False):
        args.save_similarity = False
    if getattr(args, "no_save_mask", False):
        args.save_mask = False
    
    # 构建路径
    args.ckpt_paths = [os.path.join(args.ckpt_root_path, args.dataset_name + f"_{args.index}_{level}") for level in [1, 2, 3]]
    args.output_path = os.path.join(args.output_dir, args.dataset_name + f"_{args.index}")
    
    os.makedirs(args.output_path, exist_ok=True)
    
    safe_state(args.quiet)
    print(f"配置:")
    print(f"  数据集: {args.dataset_name}")
    print(f"  模型索引: {args.index}")
    print(f"  Checkpoint路径: {args.ckpt_paths}")
    print(f"  输出路径: {args.output_path}")
    print(f"  Checkpoint: {args.checkpoint}")
    
    # 确定查询列表
    if getattr(args, 'queries', None):
        query_texts = args.queries
    elif getattr(args, "query", None):
        query_texts = [args.query]
    else:
        # 默认查询（针对teatime场景）
        query_texts = ["teapot", "book", "cup", "spoon"]
        print(f"未指定查询，使用默认查询: {query_texts}")
    
    # 确定视图列表
    view_indices = args.view_indices if getattr(args, 'view_indices', None) is not None else [args.view_idx]
    
    print(f"  查询列表: {query_texts}")
    print(f"  视图索引: {view_indices}")
    
    # 提取参数
    model_params = model.extract(args)
    pipeline_params = pipeline.extract(args)
    
    with torch.no_grad():
        if getattr(args, "gt_json", None):
            visualize_from_gt_json(model_params, pipeline_params, args)
        else:
            if len(query_texts) == 1 and len(view_indices) == 1:
                # 单个查询，单个视图
                visualize_single_query(
                    model_params, 
                    pipeline_params, 
                    args,
                    query_texts[0],
                    view_indices[0]
                )
            else:
                # 多个查询或多个视图
                visualize_multiple_queries(
                    model_params, 
                    pipeline_params, 
                    args,
                    query_texts,
                    view_indices
                )
    
    print("\n可视化完成！")

