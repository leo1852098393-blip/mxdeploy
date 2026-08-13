"""测试模型下载器（deploy 前置）。"""

from __future__ import annotations

import os
from unittest import mock

from mxdeploy.deploy.downloader import (
    _SilentTqdm,
    _download_file,
    ensure_model_local,
    is_local_path,
)


class FakeFileInfo:
    def __init__(self, path, size):
        self.path = path
        self.size = size
        self.type = "file"


class TestIsLocalPath:
    def test_local_dir(self, tmp_path):
        assert is_local_path(str(tmp_path)) is True

    def test_hf_name(self):
        assert is_local_path("Qwen/Qwen2.5-0.5B-Instruct") is False


class TestSilentTqdm:
    def test_duck_typing(self):
        t = _SilentTqdm(total=100)
        t.update(10)
        t.close()
        with t:
            pass
        assert True


class TestDownloadFile:
    def test_streams_and_calls_back(self, tmp_path):
        """流式下载：按块写入并回调字节数。"""
        chunks = [b"x" * 100, b"y" * 100, b""]
        resp = mock.Mock()
        resp.read.side_effect = chunks
        resp.headers = {"Content-Length": "200"}
        calls = []

        dest = str(tmp_path / "sub" / "model.bin")
        with mock.patch(
            "urllib.request.urlopen", return_value=mock.MagicMock(
                __enter__=lambda s: resp, __exit__=lambda *a: False
            )
        ):
            _download_file("http://x/resolve/main/model.bin", dest, lambda n: calls.append(n))

        assert os.path.exists(dest)
        assert open(dest, "rb").read() == b"x" * 100 + b"y" * 100
        assert calls == [100, 100]

    def test_retry_on_incomplete_read(self, tmp_path):
        """连接中断后自动重试，半截文件被清除。"""
        import http.client

        chunks_ok = [b"z" * 50, b""]
        resp_ok = mock.Mock()
        resp_ok.read.side_effect = chunks_ok
        resp_ok.headers = {}

        calls = []
        dest = str(tmp_path / "m.bin")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=[
                mock.MagicMock(
                    __enter__=mock.Mock(
                        side_effect=http.client.IncompleteRead(b"partial")
                    ),
                    __exit__=lambda *a: False,
                ),
                mock.MagicMock(
                    __enter__=lambda s: resp_ok, __exit__=lambda *a: False
                ),
            ],
        ), mock.patch("time.sleep"):
            _download_file(
                "http://x/resolve/main/m.bin", dest, lambda n: calls.append(n)
            )

        assert open(dest, "rb").read() == b"z" * 50
        assert calls == [50]

    def test_gives_up_after_retries(self, tmp_path):
        """重试耗尽后抛出异常。"""
        import http.client

        import pytest

        dest = str(tmp_path / "m.bin")
        fail = mock.MagicMock(
            __enter__=mock.Mock(
                side_effect=http.client.IncompleteRead(b"x")
            ),
            __exit__=lambda *a: False,
        )
        with mock.patch(
            "urllib.request.urlopen", side_effect=[fail, fail, fail]
        ), mock.patch("time.sleep"):
            with pytest.raises(http.client.IncompleteRead):
                _download_file("http://x/resolve/main/m.bin", dest, None)


class TestEnsureModelLocal:
    def test_local_path_passthrough(self, tmp_path):
        assert ensure_model_local(str(tmp_path)) == str(tmp_path)

    def test_download_flow(self, tmp_path, monkeypatch):
        """HF 模型名：按文件列表下载，回调进度递增。"""
        calls = []
        fake_api = mock.Mock()
        fake_api.list_repo_tree.return_value = [
            FakeFileInfo("config.json", 100),
            FakeFileInfo("model.safetensors", 900),
        ]
        monkeypatch.setattr("mxdeploy.deploy.downloader.HfApi", lambda: fake_api)

        model_dir = str(tmp_path / "models")

        def fake_download(url, dest, on_bytes, retries=3):
            on_bytes(200)
            on_bytes(200)

        with mock.patch(
            "mxdeploy.deploy.downloader._download_file", side_effect=fake_download
        ) as mock_dl:
            result = ensure_model_local(
                "Qwen/Qwen2.5-0.5B-Instruct",
                model_dir=model_dir,
                on_progress=lambda d, t, n: calls.append((d, t, n)),
            )
        assert result == os.path.join(model_dir, "Qwen--Qwen2.5-0.5B-Instruct")
        assert mock_dl.call_count == 2
        assert calls[0] == (200, 1000, 1)
        assert calls[1] == (400, 1000, 1)  # 字节级累积（平滑）
        assert calls[-1] == (1000, 1000, 2)

    def test_download_tree_fallback(self, tmp_path, monkeypatch):
        """仓库树不可用时走 snapshot_download 兜底。"""
        fake_api = mock.Mock()
        fake_api.list_repo_tree.side_effect = Exception("network error")
        fake_api.list_repo_files.side_effect = Exception("network error")
        monkeypatch.setattr("mxdeploy.deploy.downloader.HfApi", lambda: fake_api)
        monkeypatch.setattr("mxdeploy.deploy.downloader.snapshot_download", mock.Mock())

        calls = []
        ensure_model_local(
            "Qwen/Qwen2.5-0.5B-Instruct",
            model_dir=str(tmp_path / "m"),
            on_progress=lambda d, t, n: calls.append((d, t, n)),
        )
        assert calls == [(1, 1, 1)]
