"""模型下载：deploy 前置步骤。

HF 模型名下到本地缓存目录，供 vLLM 直接加载；
用 urllib 流式下载，字节级进度通过回调交给上层渲染（终端进度条 / 文字行）。
"""

from __future__ import annotations

import http.client
import os
import time
import urllib.request
from typing import Callable, Optional

from huggingface_hub import HfApi, snapshot_download
from tqdm import tqdm

DEFAULT_MODEL_DIR = os.path.expanduser("~/.cache/mxdeploy/models")
_CHUNK = 256 * 1024  # 256KB


class _SilentTqdm(tqdm):
    """静默 tqdm：禁掉 snapshot_download 兜底分支的内部输出。"""

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def is_local_path(model: str) -> bool:
    """模型参数是否为本地已存在的目录。"""
    return os.path.isdir(model)


def _repo_files_with_sizes(api: HfApi, repo: str) -> list:
    """获取仓库文件列表及大小。首选 tree API，退化为 files + paths-info。"""
    try:
        entries = list(api.list_repo_tree(repo, recursive=True))
        files = [e for e in entries if getattr(e, "type", "") == "file"]
        if files and all(getattr(f, "size", 0) or 0 for f in files):
            return files
    except Exception:
        pass
    # 退化：list_repo_files + get_paths_info（返回 RepoFile：有 path/size，无 type）
    try:
        names = api.list_repo_files(repo)
        infos = api.get_paths_info(repo, names)
        return [
            f
            for f in infos
            if getattr(f, "path", None) and getattr(f, "size", None) is not None
        ]
    except Exception:
        return []


def _download_once(
    url: str, dest: str, on_bytes: Optional[Callable[[int], None]]
) -> None:
    """流式下载单个文件到 dest，每块回调 on_bytes(字节数)。"""
    req = urllib.request.Request(url, headers={"User-Agent": "mxdeploy"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(_CHUNK)
            if not chunk:
                break
            f.write(chunk)
            if on_bytes:
                on_bytes(len(chunk))


def _download_file(
    url: str,
    dest: str,
    on_bytes: Optional[Callable[[int], None]],
    retries: int = 3,
) -> None:
    """带重试的流式下载（hf-mirror 偶发连接中断，重试 + 清半截文件）。"""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    for attempt in range(retries):
        try:
            _download_once(url, dest, on_bytes)
            return
        except (http.client.IncompleteRead, OSError, http.client.HTTPException) as e:
            if attempt == retries - 1:
                raise
            if os.path.exists(dest):
                os.remove(dest)
            time.sleep(2 * (attempt + 1))


def ensure_model_local(
    model: str,
    model_dir: str = DEFAULT_MODEL_DIR,
    on_progress: Optional[Callable[[int, int, int], None]] = None,
) -> str:
    """确保模型在本地，返回 vLLM 可直接加载的路径。

    - 本地路径：原样返回（不下载）
    - HF 模型名（如 Qwen/Qwen2.5-0.5B-Instruct）：下载到 model_dir
    - on_progress(done_bytes, total_bytes, files_done) 下载过程中持续回调
    """
    if is_local_path(model):
        return model

    api = HfApi()
    repo_dir = os.path.join(model_dir, model.replace("/", "--"))
    os.makedirs(repo_dir, exist_ok=True)

    files = _repo_files_with_sizes(api, model)
    total = sum(getattr(f, "size", 0) or 0 for f in files)
    done = 0

    if files:
        for i, f in enumerate(files, 1):
            size = getattr(f, "size", 0) or 0
            # 可变状态：base=文件开始前累计，acc=当前文件已下载字节（平滑累积）
            file_state = {"base": done, "acc": 0}

            def _on_bytes(n: int, _st: dict = file_state, _i: int = i) -> None:
                _st["acc"] += n
                if on_progress:
                    on_progress(min(_st["base"] + _st["acc"], total), total, _i)

            url = f"{_endpoint()}/{model}/resolve/main/{f.path}"
            dest = os.path.join(repo_dir, f.path)
            _download_file(url, dest, _on_bytes)
            done += size
            if on_progress:
                on_progress(done, total, i)
        return repo_dir

    # 兜底：snapshot_download（无字节级进度）
    snapshot_download(
        repo_id=model,
        local_dir=repo_dir,
        tqdm_class=_SilentTqdm,
    )
    if on_progress:
        on_progress(1, 1, 1)
    return repo_dir
