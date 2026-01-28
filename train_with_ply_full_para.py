import subprocess
import sys
import os
import queue
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==================== 配置区域 ====================
DADA_SET = 'scannet'
 
if DADA_SET == 'scannetpp':
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/scannet_fuse_fin")

    SCENE_LIST = [
        # "027cd6ea0f" # large,
        "09d6e808b4", 
        "0a7cc12c0e",
        "0b031f3119",
        "0d8ead0038",
        "116456116b",
        "17a5e7d36c",
        "1cefb55d50",
        # "20871b98f3" # large
    ]

    SCENE_LIST = [
        # "0a7cc12c0e",
        "09d6e808b4",
        "20871b98f3",
    ]

    output_root = Path("output_fin/scannetpp")

if DADA_SET == 'dl3dv':
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liuyifei/dl3dv_merge")

    SCENE_LIST = [
        "0bfab69b5b2b692d066b4435f2f6406357772aa53a3e17c3e0b8598083848a7a",
        "2d52e65f703cf307013273ffeea79b76db153d665294becb16f00477aac05a88",
        "5b1e56386e263f2324365d2c623d6b746280aa4f5a6257bb0ba66e5dff135c8a",     
        "7ae35f524e63aa86d1985f1c59dfd7a29cbd6069770ee26506ac26705917d9ea",
        "7ed574ca0081fa9a8c879a4b360ec7b274b3a9d248c1a6e66bd1e1d1c47bea4b",
        "7f5f6eac88ce535147bb9a7740635901929af1b08fbf0dd1adf28bf8aeee380a",
        "b3d3847b167ee770b105de4388108a1b8f3bfaa430d4d6ff0ba910d271d8a487",
        "c07ac2cdc0dddc8fe07c42258725ca0a5b486dcaccaef4fcbe8f5311cdee46fc",
        "cd6c19a00fe93297c128769f81f7778f8c2b7a6ca7d1ca780b3f83803cdc2082",
    ]

    SCENE_LIST = [
        "0bfab69b5b2b692d066b4435f2f6406357772aa53a3e17c3e0b8598083848a7a",
        "2d52e65f703cf307013273ffeea79b76db153d665294becb16f00477aac05a88",
        "5b1e56386e263f2324365d2c623d6b746280aa4f5a6257bb0ba66e5dff135c8a",     
        "7ae35f524e63aa86d1985f1c59dfd7a29cbd6069770ee26506ac26705917d9ea",
    ]

    output_root = Path("output_fin/dl3dv")

if DADA_SET == 'scannet':
    DATA_ROOT = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/scannet_datas/scannet_pgsr_eval")

    SCENE_LIST = [
        "scene0124_00",
        "scene0181_02",
        "scene0204_02",
        "scene0347_02",
        "scene0520_00",
    ]

    SCENE_LIST = [
        # "scene0181_02",
        "scene0204_02",
        "scene0347_02",
    ]

    output_root = Path("output_fin/scannet")

# 训练参数
INDEX = 0
TOPK = 4
ITERATIONS = 30000
LEVELS = [1, 2, 3]  # 所有需要跑的 level

# 显卡设置
NUM_GPUS = 8
GPU_IDS = list(range(NUM_GPUS))
# GPU_IDS = [6,7]

# ================================================

def run_single_task(task_args):
    """
    最小任务单元：跑一个场景的一个 Level
    """
    scene_name, level, gpu_queue = task_args
    
    # 1. 申请 GPU
    gpu_id = gpu_queue.get()
    
    # 构造路径
    scene_path = DATA_ROOT / scene_name
    start_ply_path = scene_path / "output" / scene_name / "point_cloud" / "iteration_30000" / "point_cloud.ply" # scannet_fuse

    if not start_ply_path.exists():
        start_ply_path = scene_path / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        if not start_ply_path.exists():
            print(f"[GPU {gpu_id}] [跳过] {task_id} 找不到 ply 文件：{start_ply_path}")
            return
    
    # 注意：如果多个 Level 同时往同一个文件夹写 checkpoint/log，可能会有冲突。
    # 如果你的代码内部没有处理子文件夹，建议在这里把 output_dir 区分开，比如加后缀
    # output_model_dir = Path(f"output_pgsr/{scene_name}_{INDEX}_L{level}") 
    
    output_model_dir = output_root / f"{scene_name}_{INDEX}"

    # 设置环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    task_id = f"[{scene_name}|L{level}]"
    print(f"[GPU {gpu_id}] 启动任务 {task_id}")

    cmd = [
        sys.executable, "train_nogui.py",
        "-s", str(scene_path),
        "-m", str(output_model_dir),
        "--start_ply", str(start_ply_path),
        "--feature_level", str(level),
        "--vq_layer_num", "1",
        "--codebook_size", "64",
        "--cos_loss",
        "--topk", str(TOPK),
        "--iterations", str(ITERATIONS),
        # "--train_subset_first_n", "1",
        # "--resolution", "512",
        # "--train_subset_schedule", "0:0.02,20000:0.04,30000:0.06,40000:0.08,50000:0.1",
        "--train_subset_count_schedule", "0:100,5000:200,10000:1000,40000:400,50000:500",
        # "--train_subset_schedule", "0:0.1,20000:0.2,30000:0.3,40000:0.4,50000:0.5",
        # "--language_feature_lr", "0.0003",
        # "--accum_iter", "12",
        # "--topk", "8",
        # "-r", "2"
    ]

    start_checkpoint_path = output_root / f"{scene_name}_{INDEX}_{level}" / "chkpnt10000.pth"
    print(f"[GPU {gpu_id}] [检查点文件] {start_checkpoint_path}")
    if start_checkpoint_path.exists():
        print(f"[GPU {gpu_id}] [使用] {task_id} 检查点文件")
        cmd.append("--start_checkpoint")
        cmd.append(str(start_checkpoint_path))

    try:
        # 检查 ply
        if not start_ply_path.exists():
            print(f"[GPU {gpu_id}] [跳过] {task_id} 找不到 ply 文件：{start_ply_path}")
            return

        subprocess.run(cmd, check=True, env=env)
        print(f"[GPU {gpu_id}] [完成] {task_id}")

    except subprocess.CalledProcessError:
        print(f"[GPU {gpu_id}] [失败] {task_id} 训练报错退出！")
    except Exception as e:
        print(f"[GPU {gpu_id}] [错误] {task_id}: {e}")
    finally:
        # 2. 必须归还 GPU
        gpu_queue.put(gpu_id)

def main():
    if not Path("train.py").exists():
        print("错误：找不到 train.py")
        sys.exit(1)

    # 初始化 GPU 队列
    gpu_queue = queue.Queue()
    for gid in GPU_IDS:
        gpu_queue.put(gid)

    # 3. 展开所有任务 (Flatten)
    # 任务列表：[(场景A, L1), (场景A, L2), (场景A, L3), (场景B, L1)...]
    all_tasks = []
    for scene in SCENE_LIST:
        for level in LEVELS:
            all_tasks.append((scene, level, gpu_queue))

    print(f"总任务数: {len(all_tasks)} (Scenes: {len(SCENE_LIST)} * Levels: {len(LEVELS)})")
    print(f"并发数: {len(GPU_IDS)}")
    print("开始执行...\n")

    # 4. 并发执行
    with ThreadPoolExecutor(max_workers=len(GPU_IDS)) as executor:
        futures = [executor.submit(run_single_task, task) for task in all_tasks]
        
        for future in as_completed(futures):
            pass

    print("\n所有训练任务结束。")

if __name__ == "__main__":
    main()