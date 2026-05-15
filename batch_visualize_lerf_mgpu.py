import os
import sys
import time
import queue
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 配置区域（按需修改）=================
#
# 目标：批量跑 visualize_lerf.py（GT驱动模式）
# - root + scene_list
# - 每个 scene 一个进程
# - 多 GPU 并行（通过 CUDA_VISIBLE_DEVICES 分配）
# - 每个 scene 一份 view 列表（直接写在本脚本里）
# - 每个 scene 一个 log 文件，失败自动重试
#
# ------------------------------------------------------
OUTPUT_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/datas/2dseg/visualize_2/scannet_30k")
DEFAULT_VIEW_IMAGE_NAMES = ["frame_00020", "frame_00256", "frame_00136"]
DATASET_NAME = "scannet"
# ======================================================
if DATASET_NAME == "dl3dv":
    # dl3dv
    # 1) 数据根目录（source_path = DATA_ROOT / scene_id）
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/dl3dv_merge")
    #
    # 2) GT JSON 根目录（gt_json = GT_JSON_ROOT / f"{scene_id}.json"）
    GT_JSON_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/datas/2dseg/dl3dv")
    #
    # 3) ckpt 根目录（对应 visualize_lerf.py 的 --ckpt_root_path）
    CKPT_ROOT_PATH = Path("./output_dl3dv")
    #
    # 4) 输出根目录（会传给 visualize_lerf.py 的 --output_dir）
    #    visualize_lerf.py 内部会再拼：output_path = output_dir / f"{dataset_name}_{index}"
    #    如果你希望输出最终为：OUTPUT_ROOT/<scene>/<scene>_0/...，就保持下面写法不变。
    #
    # 5) 场景列表
    SCENE_LIST = [
        "0bfab69b5b2b692d066b4435f2f6406357772aa53a3e17c3e0b8598083848a7a",
        "7ed574ca0081fa9a8c879a4b360ec7b274b3a9d248c1a6e66bd1e1d1c47bea4b",
        "cd6c19a00fe93297c128769f81f7778f8c2b7a6ca7d1ca780b3f83803cdc2082",
    ]
    #
    # 6) 每个场景的 view 列表（按 image stem，支持 frame_00020 这种）
    #    - 如果某个 scene 不在 dict 里，会回退到 DEFAULT_VIEW_IMAGE_NAMES

    SCENE_TO_VIEW_IMAGE_NAMES = {
        "0bfab69b5b2b692d066b4435f2f6406357772aa53a3e17c3e0b8598083848a7a": ["frame_00020", "frame_00256", "frame_00136"],
        "7ed574ca0081fa9a8c879a4b360ec7b274b3a9d248c1a6e66bd1e1d1c47bea4b": ["frame_00005", "frame_00233", "frame_00363"],
        "cd6c19a00fe93297c128769f81f7778f8c2b7a6ca7d1ca780b3f83803cdc2082": ["frame_00007", "frame_00295", "frame_00143"],
    }
    #

# ======================================================
if DATASET_NAME == "scannetpp":
# scannetpp
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/scannet_fuse_fin")
    #
    # 2) GT JSON 根目录（gt_json = GT_JSON_ROOT / f"{scene_id}.json"）
    GT_JSON_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/datas/2dseg/scannetpp")
    #
    # 3) ckpt 根目录（对应 visualize_lerf.py 的 --ckpt_root_path）
    CKPT_ROOT_PATH = Path("./output_fin/scannetpp")
    #
    # 4) 输出根目录（会传给 visualize_lerf.py 的 --output_dir）
    #    visualize_lerf.py 内部会再拼：output_path = output_dir / f"{dataset_name}_{index}"
    #    如果你希望输出最终为：OUTPUT_ROOT/<scene>/<scene>_0/...，就保持下面写法不变。
    #
    # 5) 场景列表
    SCENE_LIST = [
        # "0a7cc12c0e",
        "09d6e808b4",
        "20871b98f3",
    ]
    #
    # 6) 每个场景的 view 列表（按 image stem，支持 frame_00020 这种）
    #    - 如果某个 scene 不在 dict 里，会回退到 DEFAULT_VIEW_IMAGE_NAMES
    SCENE_TO_VIEW_IMAGE_NAMES = {
        "0a7cc12c0e": ["DSC05827", "DSC05897", "DSC06060"],
        "09d6e808b4": ["DSC05296", "DSC05423", "DSC05740"],
        "20871b98f3": ["bce822e9_DSC00002", "bce822e9_DSC00861", "bce822e9_DSC01029"],
    }

# ======================================================
# scannet
if DATASET_NAME == "scannet":
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/scannet_datas/scannet_pgsr_eval")
    #
    # 2) GT JSON 根目录（gt_json = GT_JSON_ROOT / f"{scene_id}.json"）
    GT_JSON_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/datas/2dseg/scannet")
    #
    # 3) ckpt 根目录（对应 visualize_lerf.py 的 --ckpt_root_path）
    CKPT_ROOT_PATH = Path("./output_fin/scannet")
    #
    # 4) 输出根目录（会传给 visualize_lerf.py 的 --output_dir）
    #    visualize_lerf.py 内部会再拼：output_path = output_dir / f"{dataset_name}_{index}"
    #    如果你希望输出最终为：OUTPUT_ROOT/<scene>/<scene>_0/...，就保持下面写法不变。
    #
    # 5) 场景列表
    SCENE_LIST = [
        "scene0204_02",
        "scene0347_02",
        "scene0181_02",
    ]
    #
    # 6) 每个场景的 view 列表（按 image stem，支持 frame_00020 这种）
    #    - 如果某个 scene 不在 dict 里，会回退到 DEFAULT_VIEW_IMAGE_NAMES
    SCENE_TO_VIEW_IMAGE_NAMES = {
          "scene0204_02": ["00870", "00060", "00420"],
          "scene0347_02": ["00000", "01125", "00585"],
          "scene0181_02": ["00105", "00930", "00495"],
    }
# ======================================================    

# 7) 运行超参（与 visualize_lerf.py 参数对应）
INDEX = "0"
CHECKPOINT = 30000
TOPK = 4
MASK_THRESH = 0.53
INCLUDE_FEATURE = True
QUICK_RENDER = True
#
# 输出开关：visualize_lerf.py 默认只输出 similarity.png + mask.png
SAVE_RGB = True
SAVE_HEATMAP = False
SAVE_OVERLAY = False
#
# 8) 多 GPU 并发
GPU_IDS = [0,1,2,3]  # 例：[0,1,2,3]
GPU_IDS = [0]
#
# 9) 失败重试
MAX_RETRY = 3
RETRY_SLEEP_SEC = 30
RETRY_BACKOFF = 1.5
#
# 10) 日志目录（每个 scene 一个 log 文件）
LOG_DIR = Path("./logs/visualize_lerf_mgpu")
#
# ======================================================


def _get_views_for_scene(scene_id: str) -> list[str]:
    views = SCENE_TO_VIEW_IMAGE_NAMES.get(scene_id, None)
    if views is None or len(views) == 0:
        return list(DEFAULT_VIEW_IMAGE_NAMES)
    return list(views)


def _build_scene_config(scene_id: str) -> dict:
    source_path = (DATA_ROOT / scene_id).resolve()
    gt_json = (GT_JSON_ROOT / f"{scene_id}.json").resolve()

    # 为了让 get_combined_args() 读取 cfg_args，建议给 -m 指到 level_1 目录
    model_path = (CKPT_ROOT_PATH / f"{scene_id}_{INDEX}_1").resolve()
    ckpt_dir2 = (CKPT_ROOT_PATH / f"{scene_id}_{INDEX}_2").resolve()
    ckpt_dir3 = (CKPT_ROOT_PATH / f"{scene_id}_{INDEX}_3").resolve()

    # 输出：每个 scene 单独一个输出目录（对齐你 launch.json 的习惯）
    output_dir = (OUTPUT_ROOT / scene_id).resolve()

    return {
        "scene_id": scene_id,
        "source_path": source_path,
        "gt_json": gt_json,
        "model_path": model_path,
        "ckpt_dir2": ckpt_dir2,
        "ckpt_dir3": ckpt_dir3,
        "output_dir": output_dir,
        "view_image_names": _get_views_for_scene(scene_id),
    }


def _build_cmd(cfg: dict) -> list[str]:
    cmd = [
        sys.executable,
        "visualize_lerf.py",
        "-s",
        str(cfg["source_path"]),
        "-m",
        str(cfg["model_path"]),
        "--dataset_name",
        str(cfg["scene_id"]),
        "--index",
        str(INDEX),
        "--ckpt_root_path",
        str(CKPT_ROOT_PATH.resolve()),
        "--output_dir",
        str(cfg["output_dir"]),
        "--checkpoint",
        str(int(CHECKPOINT)),
        "--topk",
        str(int(TOPK)),
        "--gt_json",
        str(cfg["gt_json"]),
        "--mask_thresh",
        str(float(MASK_THRESH)),
    ]

    if INCLUDE_FEATURE:
        cmd.append("--include_feature")
    if QUICK_RENDER:
        cmd.append("--quick_render")

    view_names = cfg.get("view_image_names", [])
    if view_names:
        cmd += ["--view_image_names", *[str(v) for v in view_names]]

    if SAVE_RGB:
        cmd.append("--save_rgb")
    if SAVE_HEATMAP:
        cmd.append("--save_heatmap")
    if SAVE_OVERLAY:
        cmd.append("--save_overlay")

    return cmd


def process_single_scene(scene_data):
    scene_id, gpu_queue = scene_data
    gpu_id = gpu_queue.get()

    try:
        cfg = _build_scene_config(scene_id)
        cmd = _build_cmd(cfg)

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = str(scene_id).replace("/", "__")
        log_path = (LOG_DIR / f"{safe_name}.log").resolve()

        # 基本路径检查（缺哪个就跳过）
        missing = []
        if not cfg["source_path"].exists():
            missing.append(f"source_path={cfg['source_path']}")
        if not cfg["gt_json"].exists():
            missing.append(f"gt_json={cfg['gt_json']}")
        if not cfg["model_path"].exists():
            missing.append(f"model_path(-m)={cfg['model_path']}")
        if not cfg["ckpt_dir2"].exists():
            missing.append(f"ckpt_dir2={cfg['ckpt_dir2']}")
        if not cfg["ckpt_dir3"].exists():
            missing.append(f"ckpt_dir3={cfg['ckpt_dir3']}")

        if missing:
            msg = "[SKIP] missing: " + ", ".join(missing)
            print(f"[GPU {gpu_id}] {scene_id} {msg}")
            try:
                with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
                    logf.write(msg + "\n")
            except Exception:
                pass
            return {"scene": scene_id, "status": "skipped", "attempts": 0, "log": str(log_path)}

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        sleep_s = float(RETRY_SLEEP_SEC)
        last_err = None
        with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
            logf.write(
                f"\n===== START scene={scene_id} gpu={gpu_id} time={time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
            )
            logf.write(f"cmd: {' '.join(cmd)}\n")

            for attempt in range(1, int(MAX_RETRY) + 1):
                try:
                    print(f"[GPU {gpu_id}] 开始: {scene_id} attempt {attempt}/{MAX_RETRY} -> {log_path}")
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
                    print(f"[GPU {gpu_id}] [成功] {scene_id}")
                    return {"scene": scene_id, "status": "success", "attempts": attempt, "log": str(log_path)}
                except subprocess.CalledProcessError as e:
                    last_err = e
                    logf.write(f"\n[FAIL] CalledProcessError: returncode={getattr(e, 'returncode', None)}\n")
                    if attempt >= int(MAX_RETRY):
                        break
                    print(
                        f"[GPU {gpu_id}] [失败] {scene_id} attempt {attempt}/{MAX_RETRY}，"
                        f"{int(sleep_s)}s 后重试... -> {log_path}"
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
                        f"[GPU {gpu_id}] [异常] {scene_id}: {e} attempt {attempt}/{MAX_RETRY}，"
                        f"{int(sleep_s)}s 后重试... -> {log_path}"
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
        gpu_queue.put(gpu_id)


def main():
    program = Path("visualize_lerf.py")
    if not program.exists():
        print(f"错误：找不到 {program}（请在仓库根目录运行）")
        sys.exit(1)

    print(f"DATA_ROOT: {DATA_ROOT.resolve()}")
    print(f"GT_JSON_ROOT: {GT_JSON_ROOT.resolve()}")
    print(f"CKPT_ROOT_PATH: {CKPT_ROOT_PATH.resolve()}")
    print(f"OUTPUT_ROOT: {OUTPUT_ROOT.resolve()}")
    print(f"GPU_IDS: {GPU_IDS}")
    print(f"场景数: {len(SCENE_LIST)}")
    print(f"日志目录: {LOG_DIR.resolve()}\n")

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

    print("\n所有并发任务结束。")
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

