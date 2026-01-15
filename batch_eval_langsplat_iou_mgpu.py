import subprocess
import sys
import os
import queue
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 配置区域（按需修改）=================

# 1) 场景数据根目录（每个 scene 下需包含 COLMAP: sparse/0 与 images/）
#    对应 eval_langsplat_iou.py 的 -s/--source_path
DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/scannet_fuse")

# 2) GT JSON 根目录（每个场景一个 <scene_id>.json 文件）
GT_JSON_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/scannetpp_2d_gt")

# 3) output_pgsr 根目录（对应 eval_langsplat_iou.py 的 --ckpt_root）
CKPT_ROOT = Path("./output_pgsr")

# 4) 待评估场景列表（scene_id）
SCENE_LIST = [
    "027cd6ea0f", 
    "09d6e808b4",
    "0a7cc12c0e", 
    "0b031f3119",
    "0d8ead0038",
    "116456116b",
    "17a5e7d36c",
    "1cefb55d50",
    "20871b98f3"
]

# 5) 多 GPU 并发设置
NUM_GPUS = 8
GPU_IDS = list(range(NUM_GPUS))  # 或者手动指定，如 [4,5,6,7]
GPU_IDS = [6,7]

# 6) 评估超参（等价于 eval_langsplat_iou.py 参数）
CKPT_PREFIX_SUFFIX = "_0"  # 默认 ckpt_prefix = f"{scene_id}{CKPT_PREFIX_SUFFIX}"
CHECKPOINT = 30000
TOPK = 4
THRESHOLD = 0.4
MINMAX_NORM = False
SAVE_VISUALS = False
MAX_IMAGES = -1  # -1 表示全部
OUTPUT_DIR = Path("./2d_iou_langsplat_outputs")

# 7) 失败重试
MAX_RETRY = 3
RETRY_SLEEP_SEC = 30
RETRY_BACKOFF = 1.5

# 8) 日志目录：每个 scene 一个 log 文件（包含子进程 stdout/stderr）
LOG_DIR = Path("./logs/eval_langsplat_iou_mgpu")

# ======================================================


def _build_scene_config(scene_id: str) -> dict:
    """
    组装单个 scene 的路径/参数。你也可以在这里按 scene_id 做特殊处理。
    """
    scene_source_path = (DATA_ROOT / scene_id).resolve()
    gt_json_path = (GT_JSON_ROOT / f"{scene_id}.json").resolve()
    ckpt_prefix = f"{scene_id}{CKPT_PREFIX_SUFFIX}"

    # 关键：为了让 get_combined_args() 读到 cfg_args，需要在命令行提供 -m/--model_path
    # 这里用 level_1 的目录（一般都有 cfg_args）
    model_path = (CKPT_ROOT / f"{ckpt_prefix}_1").resolve()

    return {
        "scene_id": scene_id,
        "source_path": scene_source_path,
        "gt_json": gt_json_path,
        "ckpt_root": CKPT_ROOT.resolve(),
        "ckpt_prefix": ckpt_prefix,
        "model_path": model_path,
    }


def _build_cmd(cfg: dict) -> list:
    cmd = [
        sys.executable,
        "eval_langsplat_iou.py",
        "-s",
        str(cfg["source_path"]),
        "-m",
        str(cfg["model_path"]),
        "--gt_json",
        str(cfg["gt_json"]),
        "--scene_id",
        str(cfg["scene_id"]),
        "--ckpt_root",
        str(cfg["ckpt_root"]),
        "--ckpt_prefix",
        str(cfg["ckpt_prefix"]),
        "--checkpoint",
        str(int(CHECKPOINT)),
        "--topk",
        str(int(TOPK)),
        "--threshold",
        str(float(THRESHOLD)),
        "--output_dir",
        str(OUTPUT_DIR.resolve()),
    ]

    if MINMAX_NORM:
        cmd.append("--minmax_norm")
    if SAVE_VISUALS:
        cmd.append("--save_visuals")
    if MAX_IMAGES is not None and int(MAX_IMAGES) > 0:
        cmd += ["--max_images", str(int(MAX_IMAGES))]

    return cmd


def process_single_scene(scene_data):
    """
    单个场景评估函数（带 GPU 申请/归还 + 日志 + 自动重试）
    """
    scene_id, gpu_queue = scene_data
    gpu_id = gpu_queue.get()

    try:
        cfg = _build_scene_config(scene_id)

        print(f"[GPU {gpu_id}] 开始评估: {scene_id}")

        safe_scene_name = str(scene_id).replace("/", "__")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = (LOG_DIR / f"{safe_scene_name}.log").resolve()

        # 基本路径检查：缺哪个就直接跳过，避免占用 GPU 做无用功
        missing = []
        if not cfg["source_path"].exists():
            missing.append(f"source_path={cfg['source_path']}")
        if not cfg["gt_json"].exists():
            missing.append(f"gt_json={cfg['gt_json']}")
        if not cfg["model_path"].exists():
            missing.append(f"model_path(-m)={cfg['model_path']}")

        if missing:
            msg = "[SKIP] missing: " + ", ".join(missing)
            print(f"[GPU {gpu_id}] {scene_id} {msg}")
            try:
                with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
                    logf.write(msg + "\n")
            except Exception:
                pass
            return {"scene": scene_id, "status": "skipped", "attempts": 0, "log": str(log_path)}

        # 只让子进程看到申请到的 GPU
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        cmd = _build_cmd(cfg)

        sleep_s = float(RETRY_SLEEP_SEC)
        last_err = None
        with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
            logf.write(
                f"\n===== START scene={scene_id} gpu={gpu_id} time={time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
            )
            logf.write(f"cmd: {' '.join(cmd)}\n")

            for attempt in range(1, int(MAX_RETRY) + 1):
                try:
                    print(f"[GPU {gpu_id}] 尝试 {attempt}/{MAX_RETRY}: {scene_id} -> log: {log_path}")
                    logf.write(
                        f"\n--- attempt {attempt}/{MAX_RETRY} time={time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"
                    )
                    subprocess.run(
                        cmd,
                        check=True,
                        env=env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    logf.write(f"\n[OK] attempt {attempt}/{MAX_RETRY}\n")
                    print(f"[GPU {gpu_id}] [成功] {scene_id} 评估完成。")
                    return {"scene": scene_id, "status": "success", "attempts": attempt, "log": str(log_path)}
                except subprocess.CalledProcessError as e:
                    last_err = e
                    logf.write(f"\n[FAIL] CalledProcessError: returncode={getattr(e, 'returncode', None)}\n")
                    if attempt >= int(MAX_RETRY):
                        break
                    print(
                        f"[GPU {gpu_id}] [失败] {scene_id} (attempt {attempt}/{MAX_RETRY})，"
                        f"{int(sleep_s)}s 后重试... -> log: {log_path}"
                    )
                    logf.write(f"[RETRY] sleep {sleep_s}s\n")
                    time.sleep(sleep_s)
                    sleep_s *= float(RETRY_BACKOFF)
                except Exception as e:
                    last_err = e
                    logf.write(f"\n[EXCEPTION] {repr(e)}\n")
                    if attempt >= int(MAX_RETRY):
                        break
                    print(
                        f"[GPU {gpu_id}] [异常] {scene_id}: {e} (attempt {attempt}/{MAX_RETRY})，"
                        f"{int(sleep_s)}s 后重试... -> log: {log_path}"
                    )
                    logf.write(f"[RETRY] sleep {sleep_s}s\n")
                    time.sleep(sleep_s)
                    sleep_s *= float(RETRY_BACKOFF)

            logf.write(
                f"\n===== END scene={scene_id} status=FAILED time={time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
            )

        print(f"[GPU {gpu_id}] [最终失败] {scene_id}，已达最大重试次数 MAX_RETRY={MAX_RETRY}")
        return {
            "scene": scene_id,
            "status": "failed",
            "attempts": int(MAX_RETRY),
            "error": repr(last_err),
            "log": str(log_path),
        }

    finally:
        # 无论成功失败，必须归还 GPU，否则会死锁
        gpu_queue.put(gpu_id)


def main():
    program = Path("eval_langsplat_iou.py")
    if not program.exists():
        print(f"错误：找不到 {program}")
        sys.exit(1)

    print(f"DATA_ROOT: {DATA_ROOT.resolve()}")
    print(f"GT_JSON_ROOT: {GT_JSON_ROOT.resolve()}")
    print(f"CKPT_ROOT: {CKPT_ROOT.resolve()}")
    print(f"可用 GPU 列表: {GPU_IDS}")
    print(f"待评估场景数: {len(SCENE_LIST)}")
    print(f"日志目录: {LOG_DIR.resolve()}\n")

    # 初始化 GPU 队列
    gpu_queue = queue.Queue()
    for gid in GPU_IDS:
        gpu_queue.put(gid)

    tasks = [(scene_id, gpu_queue) for scene_id in SCENE_LIST]

    with ThreadPoolExecutor(max_workers=len(GPU_IDS)) as executor:
        futures = [executor.submit(process_single_scene, task) for task in tasks]

        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                results.append({"scene": "<unknown>", "status": "failed", "attempts": 0, "error": repr(e)})

    success = [r for r in results if isinstance(r, dict) and r.get("status") == "success"]
    skipped = [r for r in results if isinstance(r, dict) and r.get("status") == "skipped"]
    failed = [r for r in results if isinstance(r, dict) and r.get("status") == "failed"]

    print("\n所有并发评估结束。")
    print(f"成功: {len(success)}，跳过: {len(skipped)}，失败: {len(failed)}")

    if failed:
        print("最终失败的场景列表（达到 MAX_RETRY 仍失败）：")
        for r in failed:
            print(
                f"  - {r.get('scene')} (attempts={r.get('attempts')}) "
                f"err={r.get('error')} log={r.get('log')}"
            )
        sys.exit(2)


if __name__ == "__main__":
    main()

