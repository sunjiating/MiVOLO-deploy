import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"

from huggingface_hub import snapshot_download
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


# 加载模型和处理器
class HFModelDownloader:
    def __init__(self, mirror_url=None, use_proxy=""):
        # 可选：镜像/代理
        if mirror_url:
            os.environ["HF_ENDPOINT"] = mirror_url
        if use_proxy:
            os.environ["HTTPS_PROXY"] = use_proxy
        # 强制离线（可选）：下载完成后开启更安全
        # os.environ["HF_HUB_OFFLINE"] = "1"
        # warnings.filterwarnings("ignore", category=FutureWarning)

    def download(self, model_name, cache_dir, force=False):
        """下载完整模型仓库"""
        snapshot_download(
            repo_id=model_name,
            repo_type="model",
            cache_dir=cache_dir,  # 缓存根目录
            local_dir=None,                 # 让函数返回实际快照目录
            local_dir_use_symlinks=False,   # Windows 下关掉软链更省心
            resume_download=True,
            force_download=force,
            tqdm_class=tqdm,
            # 覆盖 safetensors + 常见配置/分词器文件
            allow_patterns=[
                "*.safetensors", "*.bin", "*.json",
                "tokenizer.*", "vocab.*", "merges.txt", "special_tokens_map.json",
                "*.py", "*.txt"  # 模型代码/词表等
            ],
        )
        return self.load_model(model_name, cache_dir)

    def load_model(self, model_name, cache_dir):
        """加载已下载的模型"""
        return (
            AutoModel.from_pretrained(model_name, cache_dir=cache_dir),
            AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        )

# 使用示例
downloader = HFModelDownloader()
model, tokenizer = downloader.download(
    model_name="iitolstykh/mivolo_v2",
    cache_dir=r"/data/sun/MiVOLO/models"
)