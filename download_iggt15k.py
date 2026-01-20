import time
import os
from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError
from requests.exceptions import ReadTimeout, ConnectionError

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ================= 配置区域 =================
REPO_ID = "lifuguan/InsScene-15K"
LOCAL_DIR = "/mnt/shared-storage-gpfs2/solution-gpfs02/liaoyuanjun/dataset/InsScene-15K"  # 下载到本地的路径
# 排除 RE10K 文件夹 (排除该文件夹下所有内容)
IGNORE_PATTERNS = ["processed_re10k/*", "processed_re10k/**"]
MAX_RETRIES = -1  # 设置为 -1 表示无限重试，直到成功
RETRY_INTERVAL = 5  # 重试间隔（秒）
MAX_WORKERS = 8     # 并发线程数，根据你的网速调整

# (可选) 启用 hf_transfer 加速下载
# 如果没有安装 hf_transfer，这行代码不会报错，但也不会加速
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" 
# ===========================================

def download_dataset():
    retries = 0
    while True:
        try:
            print(f"\n[Attempt {retries + 1}] 开始同步数据集: {REPO_ID} ...")
            print(f"目标目录: {LOCAL_DIR}")
            print(f"排除内容: {IGNORE_PATTERNS}")
            
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                local_dir=LOCAL_DIR,
                ignore_patterns=IGNORE_PATTERNS,
                resume_download=True,  # 关键：开启断点续传
                max_workers=MAX_WORKERS,
                # token="YOUR_HF_TOKEN" # 如果是私有数据集或需要认证，取消注释填入token
            )
            
            print("\n" + "="*40)
            print("🎉 下载全部完成！(Download Complete)")
            print("="*40)
            break # 成功则退出循环

        except (Exception, KeyboardInterrupt) as e:
            # 捕获 Ctrl+C 手动停止
            if isinstance(e, KeyboardInterrupt):
                print("\n用户手动停止下载。")
                break
            
            # 处理网络错误或其他异常
            print(f"\n❌ 下载出错: {e}")
            
            if MAX_RETRIES != -1 and retries >= MAX_RETRIES:
                print("达到最大重试次数，停止脚本。")
                break
            
            print(f"⏳ {RETRY_INTERVAL} 秒后自动重试，将继续断点续传...")
            time.sleep(RETRY_INTERVAL)
            retries += 1

if __name__ == "__main__":
    download_dataset()