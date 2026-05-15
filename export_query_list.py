#!/usr/bin/env python
"""
仅根据文本 query 列表生成与 export_lsv2_final_product.py 相同格式的 queries.json：

  {"queries":[{"name":"<文本>","vector":[...512 floats...]}, ...]}

文本向量使用 OpenCLIPNetwork（与仓库其它脚本一致，L2 归一化）。
"""

import json
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import List

import numpy as np
import torch

from eval.openclip_encoder import OpenCLIPNetwork


def _collect_queries(args) -> List[str]:
    out: List[str] = []
    if getattr(args, "queries", None):
        out.extend(str(q).strip() for q in args.queries if str(q).strip())
    if getattr(args, "queries_file", None):
        p = Path(args.queries_file)
        if not p.is_file():
            raise FileNotFoundError(f"--queries_file 不存在：{p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    # 去重但保持顺序
    seen = set()
    unique: List[str] = []
    for q in out:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    return unique


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    parser = ArgumentParser(description="从文本 query 生成 queries.json（OpenCLIP 512 维向量）")
    parser.add_argument(
        "--queries",
        type=str,
        nargs="*",
        default=[],
        help="命令行中的 query 文本，可多个，如：--queries elephant camera",
    )
    parser.add_argument(
        "--queries_file",
        type=str,
        default=None,
        help="从文件读取 query，每行一条；以 # 开头的行视为注释；可与 --queries 合并",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="queries.json",
        help="输出 JSON 路径（默认当前目录 queries.json）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="编码设备（默认自动：有 CUDA 则用 cuda）",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="JSON 缩进格式化，便于阅读（文件会更大）",
    )
    args = parser.parse_args()

    queries = _collect_queries(args)
    if len(queries) == 0:
        raise SystemExit("错误：未提供任何 query。请使用 --queries 和/或 --queries_file。")

    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    clip_model = OpenCLIPNetwork(device)
    clip_model.set_positives(list(queries))
    embeds = clip_model.pos_embeds.detach().to(torch.float32).cpu().numpy()

    payload = {"queries": []}
    for name, vec in zip(queries, embeds):
        payload["queries"].append({"name": str(name), "vector": vec.astype(np.float32).tolist()})

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2 if args.pretty else None)

    print(f"[OK] 写入 {out_path}（共 {len(queries)} 条 query，dim=512，device={device}）")


if __name__ == "__main__":
    main()
