import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = '/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/huggingface_cache'
import random
import argparse
import time
import tempfile
import traceback
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import cv2
import contextlib

from dataclasses import dataclass, field
from typing import Tuple, Type
from copy import deepcopy

import torch
import torchvision
from torch import nn

try:
    import open_clip
except ImportError:
    assert False, "open_clip is not installed, install it with `pip install open-clip-torch`"


class Profiler:
    """性能分析器，用于测量各阶段耗时"""
    def __init__(self):
        self.timings = defaultdict(list)
        self.current_stage = None
        self.start_time = None
        self.use_cuda = torch.cuda.is_available()
        
    def start(self, stage_name):
        """开始计时一个阶段"""
        if self.current_stage is not None:
            self.end()
        self.current_stage = stage_name
        if self.use_cuda:
            torch.cuda.synchronize()
        self.start_time = time.time()
        
    def end(self):
        """结束当前阶段的计时"""
        if self.current_stage is None:
            return
        if self.use_cuda:
            torch.cuda.synchronize()
        elapsed = time.time() - self.start_time
        self.timings[self.current_stage].append(elapsed)
        self.current_stage = None
        
    def print_summary(self):
        """打印性能分析摘要"""
        print("\n" + "="*80)
        print("性能分析摘要 (Performance Profile Summary)")
        print("="*80)
        
        total_time = sum(sum(times) for times in self.timings.values())
        
        # 按总时间排序
        sorted_stages = sorted(
            self.timings.items(), 
            key=lambda x: sum(x[1]), 
            reverse=True
        )
        
        print(f"\n总处理时间: {total_time:.2f}秒")
        print(f"\n各阶段耗时统计:")
        print("-" * 80)
        print(f"{'阶段名称':<40} {'总时间(秒)':<15} {'平均时间(秒)':<15} {'调用次数':<10} {'占比':<10}")
        print("-" * 80)
        
        for stage_name, times in sorted_stages:
            total = sum(times)
            avg = total / len(times)
            count = len(times)
            percentage = (total / total_time * 100) if total_time > 0 else 0
            print(f"{stage_name:<40} {total:<15.2f} {avg:<15.4f} {count:<10} {percentage:<10.1f}%")
        
        print("="*80 + "\n")
        
    def get_timings(self):
        """返回所有计时数据"""
        return dict(self.timings)

# 全局profiler实例
profiler = Profiler()


@dataclass
class OpenCLIPNetworkConfig:
    _target: Type = field(default_factory=lambda: OpenCLIPNetwork)
    clip_model_type: str = "ViT-B-16"
    clip_model_pretrained: str = "laion2b_s34b_b88k"
    clip_n_dims: int = 512
    negatives: Tuple[str] = ("object", "things", "stuff", "texture")
    positives: Tuple[str] = ("",)

class OpenCLIPNetwork(nn.Module):
    def __init__(self, config: OpenCLIPNetworkConfig):
        super().__init__()
        self.config = config
        self.process = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((224, 224)),
                torchvision.transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.clip_model_type,  # e.g., ViT-B-16
            pretrained=self.config.clip_model_pretrained,  # e.g., laion2b_s34b_b88k
            precision="fp16",
        )
        model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.config.clip_model_type)
        self.model = model.to("cuda")
        self.clip_n_dims = self.config.clip_n_dims

        self.positives = self.config.positives    
        self.negatives = self.config.negatives
        with torch.no_grad():
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.positives]).to("cuda")
            self.pos_embeds = model.encode_text(tok_phrases)
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.negatives]).to("cuda")
            self.neg_embeds = model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)
        self.neg_embeds /= self.neg_embeds.norm(dim=-1, keepdim=True)

        assert (
            self.pos_embeds.shape[1] == self.neg_embeds.shape[1]
        ), "Positive and negative embeddings must have the same dimensionality"
        assert (
            self.pos_embeds.shape[1] == self.clip_n_dims
        ), "Embedding dimensionality must match the model dimensionality"

    @property
    def name(self) -> str:
        return "openclip_{}_{}".format(self.config.clip_model_type, self.config.clip_model_pretrained)

    @property
    def embedding_dim(self) -> int:
        return self.config.clip_n_dims
    
    def gui_cb(self,element):
        self.set_positives(element.value.split(";"))

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.positives]).to("cuda")
            self.pos_embeds = self.model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)

    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)  # phrases x 512
        output = torch.mm(embed, p.T)  # rays x phrases
        positive_vals = output[..., positive_id : positive_id + 1]  # rays x 1
        negative_vals = output[..., len(self.positives) :]  # rays x N_phrase
        repeated_pos = positive_vals.repeat(1, len(self.negatives))  # rays x N_phrase

        sims = torch.stack((repeated_pos, negative_vals), dim=-1)  # rays x N-phrase x 2
        softmax = torch.softmax(10 * sims, dim=-1)  # rays x n-phrase x 2
        best_id = softmax[..., 0].argmin(dim=1)  # rays x 2
        return torch.gather(softmax, 1, best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[:, 0, :]

    def encode_image(self, input):
        processed_input = self.process(input).half()
        return self.model.encode_image(processed_input)





def _atomic_npy_save(path: str, arr: np.ndarray) -> None:
    """原子保存 .npy：先写临时文件再 os.replace，避免异常中断留下半截文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".npy", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr)
        os.replace(tmp_path, path)
    finally:
        # 若中途抛异常，清理临时文件
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def sava_numpy(save_path, data):
    """兼容旧接口：save_path 不含后缀，内部写 <save_path>_{s,f}.npy。"""
    save_path_s = save_path + '_s.npy'
    save_path_f = save_path + '_f.npy'
    _atomic_npy_save(save_path_s, data['seg_maps'].numpy())
    _atomic_npy_save(save_path_f, data['feature'].numpy())


def create_one(img_chw: torch.Tensor, data_path: str, save_folder: str) -> None:
    """单张 view 计算并立即保存，避免堆内存；异常也最多影响当前 view。"""
    img_embed, seg_map = _embed_clip_sam_tiles(img_chw.unsqueeze(0), sam_encoder)

    modes = [m for m in ['default', 's', 'm', 'l'] if m in img_embed]
    lengths = [int(img_embed[m].shape[0]) for m in modes]
    total_length = int(sum(lengths))

    feature = torch.cat([img_embed[m] for m in modes], dim=0)  # CPU, fp16
    assert int(feature.shape[0]) == total_length

    seg_map_tensor = []
    lengths_cumsum = lengths.copy()
    for j in range(1, len(lengths_cumsum)):
        lengths_cumsum[j] += lengths_cumsum[j - 1]

    for j, mode in enumerate(modes):
        v = seg_map[mode]  # numpy int32, -1 表示背景
        if j == 0:
            seg_map_tensor.append(torch.from_numpy(v))
            continue
        if v.max() != -1:
            assert v.max() == lengths[j] - 1, f"{mode}, {v.max()}, {lengths[j]-1}"
            v = v.copy()
            v[v != -1] += lengths_cumsum[j - 1]
        seg_map_tensor.append(torch.from_numpy(v))

    seg_maps = torch.stack(seg_map_tensor, dim=0)  # (<=4, H, W)
    # 保持与旧格式一致：4 个层级，不存在的填 -1
    if seg_maps.shape[0] < 4:
        pad = torch.full((4 - seg_maps.shape[0],) + seg_maps.shape[1:], -1, dtype=seg_maps.dtype)
        seg_maps = torch.cat([seg_maps, pad], dim=0)

    save_path = os.path.join(save_folder, data_path.split('.')[0])
    assert total_length == int(seg_maps.max() + 1)
    sava_numpy(save_path, {'feature': feature, 'seg_maps': seg_maps})

def create_from_dataset(
    data_list,
    img_folder: str,
    save_folder: str,
    *,
    resolution: int,
    overwrite: bool = False,
    continue_on_error: bool = False,
) -> None:
    """逐 view 读取 -> 计算 -> 立即保存；支持跳过已有结果，避免大内存。"""
    profiler.start("模型移动到GPU")
    mask_generator.predictor.model.to('cuda')
    profiler.end()

    WARNED = False
    skipped = 0
    processed = 0
    failed = 0

    for data_path in tqdm(data_list, desc="Embedding images", leave=False):
        stem = data_path.split('.')[0]
        out_s = os.path.join(save_folder, stem + '_s.npy')
        out_f = os.path.join(save_folder, stem + '_f.npy')
        if (not overwrite) and os.path.exists(out_s) and os.path.exists(out_f):
            skipped += 1
            continue

        image_path = os.path.join(img_folder, data_path)
        image = cv2.imread(image_path)
        if image is None:
            msg = f"[错误] 读取失败：{image_path}"
            if continue_on_error:
                print(msg)
                failed += 1
                continue
            raise RuntimeError(msg)

        orig_w, orig_h = image.shape[1], image.shape[0]
        if resolution == -1:
            if orig_h > 1080:
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1080P), rescaling to 1080P.\n "
                          "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_h / 1080
            else:
                global_down = 1
        else:
            global_down = orig_w / resolution

        scale = float(global_down)
        new_resolution = (int(orig_w / scale), int(orig_h / scale))
        image = cv2.resize(image, new_resolution)

        img = torch.from_numpy(image).permute(2, 0, 1)  # CHW, uint8, CPU
        try:
            create_one(img, data_path, save_folder)
            processed += 1
        except Exception as e:
            failed += 1
            if continue_on_error:
                print(f"[错误] 处理失败：{data_path}，原因：{repr(e)}")
                traceback.print_exc()
                continue
            raise

    profiler.start("模型移动到CPU")
    mask_generator.predictor.model.to('cpu')
    profiler.end()

    if skipped > 0:
        print(f"[跳过] 已有结果：{skipped} 个（使用 --overwrite 可强制重算）")
    if failed > 0:
        print(f"[警告] 失败：{failed} 个（可用 --continue_on_error 跳过失败项继续跑）")
    print(f"[完成] 新处理：{processed} 个，跳过：{skipped} 个，失败：{failed} 个")

    profiler.print_summary()

def _embed_clip_sam_tiles(image, sam_encoder):
    aug_imgs = torch.cat([image])
    
    profiler.start("SAM编码总时间")
    seg_images, seg_map = sam_encoder(aug_imgs)
    profiler.end()

    clip_embeds = {}
    for mode in ['default', 's', 'm', 'l']:
        if mode not in seg_images:
            continue
        profiler.start(f"CLIP编码_{mode}")
        tiles = seg_images[mode]
        tiles = tiles.to("cuda")
        with torch.no_grad():
            clip_embed = model.encode_image(tiles)
        clip_embed /= clip_embed.norm(dim=-1, keepdim=True)
        clip_embeds[mode] = clip_embed.detach().cpu().half()
        profiler.end()
    
    return clip_embeds, seg_map

def get_seg_img(mask, image):
    image = image.copy()
    image[mask['segmentation']==0] = np.array([0, 0,  0], dtype=np.uint8)
    x,y,w,h = np.int32(mask['bbox'])
    seg_img = image[y:y+h, x:x+w, ...]
    return seg_img

def pad_img(img):
    h, w, _ = img.shape
    l = max(w,h)
    pad = np.zeros((l,l,3), dtype=np.uint8)
    if h > w:
        pad[:,(h-w)//2:(h-w)//2 + w, :] = img
    else:
        pad[(w-h)//2:(w-h)//2 + h, :, :] = img
    return pad

def filter(keep: torch.Tensor, masks_result) -> None:
    keep = keep.int().cpu().numpy()
    result_keep = []
    for i, m in enumerate(masks_result):
        if i in keep: result_keep.append(m)
    return result_keep

def mask_nms(masks, scores, iou_thr=0.7, score_thr=0.1, inner_thr=0.2, **kwargs):
    """
    Perform mask non-maximum suppression (NMS) on a set of masks based on their scores.
    
    Args:
        masks (torch.Tensor): has shape (num_masks, H, W)
        scores (torch.Tensor): The scores of the masks, has shape (num_masks,)
        iou_thr (float, optional): The threshold for IoU.
        score_thr (float, optional): The threshold for the mask scores.
        inner_thr (float, optional): The threshold for the overlap rate.
        **kwargs: Additional keyword arguments.
    Returns:
        selected_idx (torch.Tensor): A tensor representing the selected indices of the masks after NMS.
    """
    num_masks = masks.shape[0]
    profiler.start(f"mask_nms_计算IoU矩阵")

    scores, idx = scores.sort(0, descending=True)
    
    masks_ord = masks[idx.view(-1), :]
    masks_area = torch.sum(masks_ord, dim=(1, 2), dtype=torch.float)

    iou_matrix = torch.zeros((num_masks,) * 2, dtype=torch.float, device=masks.device)
    inner_iou_matrix = torch.zeros((num_masks,) * 2, dtype=torch.float, device=masks.device)
    for i in range(num_masks):
        for j in range(i, num_masks):
            intersection = torch.sum(torch.logical_and(masks_ord[i], masks_ord[j]), dtype=torch.float)
            union = torch.sum(torch.logical_or(masks_ord[i], masks_ord[j]), dtype=torch.float)
            iou = intersection / union
            iou_matrix[i, j] = iou
            # select mask pairs that may have a severe internal relationship
            if intersection / masks_area[i] < 0.5 and intersection / masks_area[j] >= 0.85:
                inner_iou = 1 - (intersection / masks_area[j]) * (intersection / masks_area[i])
                inner_iou_matrix[i, j] = inner_iou
            if intersection / masks_area[i] >= 0.85 and intersection / masks_area[j] < 0.5:
                inner_iou = 1 - (intersection / masks_area[j]) * (intersection / masks_area[i])
                inner_iou_matrix[j, i] = inner_iou
    profiler.end()

    iou_matrix.triu_(diagonal=1)
    iou_max, _ = iou_matrix.max(dim=0)
    inner_iou_matrix_u = torch.triu(inner_iou_matrix, diagonal=1)
    inner_iou_max_u, _ = inner_iou_matrix_u.max(dim=0)
    inner_iou_matrix_l = torch.tril(inner_iou_matrix, diagonal=1)
    inner_iou_max_l, _ = inner_iou_matrix_l.max(dim=0)
    
    keep = iou_max <= iou_thr
    keep_conf = scores > score_thr
    keep_inner_u = inner_iou_max_u <= 1 - inner_thr
    keep_inner_l = inner_iou_max_l <= 1 - inner_thr
    
    # If there are no masks with scores above threshold, the top 3 masks are selected
    if keep_conf.sum() == 0:
        index = scores.topk(3).indices
        keep_conf[index, 0] = True
    if keep_inner_u.sum() == 0:
        index = scores.topk(3).indices
        keep_inner_u[index, 0] = True
    if keep_inner_l.sum() == 0:
        index = scores.topk(3).indices
        keep_inner_l[index, 0] = True
    keep *= keep_conf
    keep *= keep_inner_u
    keep *= keep_inner_l

    selected_idx = idx[keep]
    return selected_idx

def masks_update(*args, **kwargs):
    # remove redundant masks based on the scores and overlap rate between masks
    masks_new = ()
    for idx, masks_lvl in enumerate(args):
        profiler.start(f"masks_update_准备数据_level_{idx}")
        seg_pred =  torch.from_numpy(np.stack([m['segmentation'] for m in masks_lvl], axis=0))
        iou_pred = torch.from_numpy(np.stack([m['predicted_iou'] for m in masks_lvl], axis=0))
        stability = torch.from_numpy(np.stack([m['stability_score'] for m in masks_lvl], axis=0))
        profiler.end()
        
        # 关键修复：将tensor移到GPU上，否则mask_nms会在CPU上运行，性能严重下降
        seg_pred = seg_pred.to('cuda')
        iou_pred = iou_pred.to('cuda')
        stability = stability.to('cuda')

        scores = stability * iou_pred
        keep_mask_nms = mask_nms(seg_pred, scores, **kwargs)
        
        profiler.start(f"masks_update_filter_level_{idx}")
        masks_lvl = filter(keep_mask_nms, masks_lvl)
        profiler.end()

        masks_new += (masks_lvl,)
    return masks_new

def sam_encoder(image):
    profiler.start("图像格式转换")
    # 检查输入图像格式和设备
    if isinstance(image, torch.Tensor):
        input_device = image.device
        input_shape = image.shape
        # 如果已经是GPU tensor，尝试直接使用，避免CPU转换
        if input_device.type == 'cuda':
            # 直接从GPU tensor转换，避免CPU roundtrip
            image_np = image[0].permute(1,2,0).cpu().numpy().astype(np.uint8)
            image = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        else:
            image = cv2.cvtColor(image[0].permute(1,2,0).numpy().astype(np.uint8), cv2.COLOR_BGR2RGB)
    else:
        image = cv2.cvtColor(image[0].permute(1,2,0).numpy().astype(np.uint8), cv2.COLOR_BGR2RGB)
    profiler.end()
    
    # pre-compute masks
    # 确保SAM模型在GPU上
    sam_device = next(mask_generator.predictor.model.parameters()).device
    if sam_device.type != 'cuda':
        print(f"[警告] SAM模型不在GPU上！device: {sam_device}")
    
    profiler.start("SAM_mask_generation")
    # SDP kernel：尽量不要强制只开flash（有些shape/驱动组合反而更慢或fallback）
    if args.sam_sdp == "auto":
        sdp_ctx = contextlib.nullcontext()
    elif args.sam_sdp == "flash":
        sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False)
    elif args.sam_sdp == "mem_efficient":
        sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)
    else:  # math
        sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)

    with sdp_ctx:
        masks_default, masks_s, masks_m, masks_l = mask_generator.generate(image)
    profiler.end()
    
    # 统计生成的mask数量
    total_masks = len(masks_default) + len(masks_s) + len(masks_m) + len(masks_l)
    if total_masks > 400:
        print(f"[性能提示] 生成了大量mask ({total_masks}个: default={len(masks_default)}, s={len(masks_s)}, m={len(masks_m)}, l={len(masks_l)})")
        print(f"[性能提示] 建议：降低 --sam_points_per_side (当前: {args.sam_points_per_side}) 或提高 --sam_pred_iou_thresh")
    
    # pre-compute postprocess
    profiler.start("masks_update_NMS处理")
    masks_default, masks_s, masks_m, masks_l = \
        masks_update(masks_default, masks_s, masks_m, masks_l, iou_thr=0.8, score_thr=0.7, inner_thr=0.5)
    profiler.end()
    
    def mask2segmap(masks, image, mode_name=""):
        seg_img_list = []
        seg_map = -np.ones(image.shape[:2], dtype=np.int32)
        for i in range(len(masks)):
            mask = masks[i]
            seg_img = get_seg_img(mask, image)
            pad_seg_img = cv2.resize(pad_img(seg_img), (224,224))
            seg_img_list.append(pad_seg_img)

            seg_map[masks[i]['segmentation']] = i
        seg_imgs = np.stack(seg_img_list, axis=0) # b,H,W,3
        seg_imgs = (torch.from_numpy(seg_imgs.astype("float32")).permute(0,3,1,2) / 255.0).to('cuda')
        return seg_imgs, seg_map

    seg_images, seg_maps = {}, {}
    profiler.start("mask2segmap_default")
    seg_images['default'], seg_maps['default'] = mask2segmap(masks_default, image, "default")
    profiler.end()
    if len(masks_s) != 0:
        profiler.start("mask2segmap_s")
        seg_images['s'], seg_maps['s'] = mask2segmap(masks_s, image, "s")
        profiler.end()
    if len(masks_m) != 0:
        profiler.start("mask2segmap_m")
        seg_images['m'], seg_maps['m'] = mask2segmap(masks_m, image, "m")
        profiler.end()
    if len(masks_l) != 0:
        profiler.start("mask2segmap_l")
        seg_images['l'], seg_maps['l'] = mask2segmap(masks_l, image, "l")
        profiler.end()
    
    # 0:default 1:s 2:m 3:l
    return seg_images, seg_maps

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


if __name__ == '__main__':
    seed_num = 42
    seed_everything(seed_num)

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--resolution', type=int, default=-1)
    parser.add_argument('--sam_ckpt_path', type=str, default="ckpts/sam_vit_h_4b8939.pth")
    # SAM性能优化参数
    parser.add_argument('--sam_points_per_side', type=int, default=32, 
                        help='SAM采样点密度，降低可提升速度但减少mask数量 (默认: 32)')
    parser.add_argument('--sam_points_per_batch', type=int, default=64,
                        help='SAM每次前向同时处理的点数，增大通常更快但更占显存 (默认: 64)')
    parser.add_argument('--sam_pred_iou_thresh', type=float, default=0.7,
                        help='SAM预测IoU阈值，提高可减少mask数量 (默认: 0.7)')
    parser.add_argument('--sam_stability_score_thresh', type=float, default=0.85,
                        help='SAM稳定性分数阈值，提高可减少mask数量 (默认: 0.85)')
    parser.add_argument('--sam_crop_n_layers', type=int, default=1,
                        help='SAM多尺度裁剪层数，设为0可禁用多尺度 (默认: 1)')
    parser.add_argument('--sam_autocast', type=str, default="off",
                        choices=["off", "fp16", "bf16"],
                        help='仅对SAM前向启用autocast；后处理强制float32以避免报错 (默认: off)')
    parser.add_argument('--sam_sdp', type=str, default="auto",
                        choices=["auto", "flash", "mem_efficient", "math"],
                        help='SDP kernel选择：auto=不强制；其余为强制指定 (默认: auto)')
    parser.add_argument('--max_images', type=int, default=-1,
                        help='仅处理前N张图用于测速/调参，-1为全部 (默认: -1)')
    parser.add_argument('--overwrite', action='store_true',
                        help='若指定则不做结果存在检查，强制重新生成 (默认: False)')
    parser.add_argument('--continue_on_error', action='store_true',
                        help='若指定则单个view失败时跳过并继续处理其余view (默认: False)')
    args = parser.parse_args()
    torch.set_default_dtype(torch.float32)

    # 轻量加速：TF32（对SAM/CLIP一般稳定；若需严格可复现可关掉）
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset_path = args.dataset_path
    sam_ckpt_path = args.sam_ckpt_path
    img_folder = os.path.join(dataset_path, 'images')
    data_list = os.listdir(img_folder)
    data_list.sort()
    if args.max_images is not None and args.max_images > 0:
        data_list = data_list[: args.max_images]

    # 输出目录（用于“已有结果则跳过”检查）
    save_folder = os.path.join(dataset_path, 'language_features')
    os.makedirs(save_folder, exist_ok=True)

    model = OpenCLIPNetwork(OpenCLIPNetworkConfig)
    sam = sam_model_registry["vit_h"](checkpoint=sam_ckpt_path).to('cuda')
    
    # print('sam to bfloat16')
    # sam.to(dtype=torch.bfloat16)
    
    # 使用命令行参数配置SAM，允许性能优化
    print(f"[SAM配置] points_per_side={args.sam_points_per_side}, "
          f"points_per_batch={args.sam_points_per_batch}, "
          f"pred_iou_thresh={args.sam_pred_iou_thresh}, "
          f"stability_score_thresh={args.sam_stability_score_thresh}, "
          f"crop_n_layers={args.sam_crop_n_layers}, "
          f"autocast={args.sam_autocast}, sdp={args.sam_sdp}")
    
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.sam_points_per_side,
        points_per_batch=args.sam_points_per_batch,
        pred_iou_thresh=args.sam_pred_iou_thresh,
        box_nms_thresh=0.7,
        stability_score_thresh=args.sam_stability_score_thresh,
        crop_n_layers=args.sam_crop_n_layers,
        crop_n_points_downscale_factor=1,
        min_mask_region_area=100,
    )

    # 将autocast配置传递给SAM predictor（仅影响前向；后处理在AMG内部会强制float32）
    if args.sam_autocast == "fp16":
        mask_generator.predictor.autocast_dtype = torch.float16
    elif args.sam_autocast == "bf16":
        mask_generator.predictor.autocast_dtype = torch.bfloat16
    else:
        mask_generator.predictor.autocast_dtype = None

    create_from_dataset(
        data_list,
        img_folder,
        save_folder,
        resolution=args.resolution,
        overwrite=args.overwrite,
        continue_on_error=args.continue_on_error,
    )