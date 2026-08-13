"""bench 模块单元测试（mock 流式响应）。"""

from __future__ import annotations

import json
import urllib.error
from unittest import mock

from mxdeploy.bench.benchmark import (
    BenchReport,
    SampleResult,
    _get_gpu_memory_mb,
    run_benchmark,
    stream_chat_completion,
)


def _fake_stream_response(chunks: list[str]):
    """构造模拟的流式响应迭代器。"""
    for c in chunks:
        yield c.encode()


class TestStreamChatCompletion:
    def test_measures_ttft_and_tokens(self):
        chunks = [
            'data: {"choices":[{"delta":{"content":"你"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"好"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"！"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        with mock.patch("urllib.request.urlopen", return_value=mock.Mock(
            __enter__=lambda s: s, __exit__=lambda *a: False,
            __iter__=lambda s: iter(_fake_stream_response(chunks)),
        )):
            ttft, tokens, err = stream_chat_completion(
                "http://x:8000", "test/model", "hi", 100
            )
            assert err == ""
            assert tokens == 3
            assert ttft > 0

    def test_error_path(self):
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("boom")):
            ttft, tokens, err = stream_chat_completion("http://x:8000", "m", "hi", 100)
            assert err != ""
            assert tokens == 0


class TestChatFallback:
    """v0.2：chat 接口失败自动 fallback 到 completions 接口。"""

    def test_fallback_to_completions(self):
        comp_chunks = [
            'data: {"choices":[{"text":"好"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        calls = []

        def fake_urlopen(req, *a, **kw):
            calls.append(req.full_url)
            if "chat/completions" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, None)
            return mock.Mock(
                __enter__=lambda s: s,
                __exit__=lambda *a: False,
                __iter__=lambda s: iter(_fake_stream_response(comp_chunks)),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            ttft, tokens, err = stream_chat_completion("http://x:8000", "m", "hi", 100)
            assert err == ""
            assert tokens == 1
            assert any("/v1/completions" in u for u in calls)

    def test_chat_ok_no_fallback(self):
        chat_chunks = [
            'data: {"choices":[{"delta":{"content":"你"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        calls = []

        def fake_urlopen(req, *a, **kw):
            calls.append(req.full_url)
            return mock.Mock(
                __enter__=lambda s: s,
                __exit__=lambda *a: False,
                __iter__=lambda s: iter(_fake_stream_response(chat_chunks)),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            ttft, tokens, err = stream_chat_completion("http://x:8000", "m", "hi", 100)
            assert err == ""
            assert tokens == 1
            assert not any("/v1/completions" in u for u in calls)


class TestBenchReport:
    def test_metrics(self):
        report = BenchReport(
            model="m", base_url="http://x", concurrency=2, requests=2, max_tokens=256,
            samples=[
                SampleResult(ttft_ms=100, total_ms=1000, tokens=100),
                SampleResult(ttft_ms=200, total_ms=2000, tokens=200),
            ],
        )
        d = report.to_dict()
        assert d["success_rate"] == 1.0
        assert d["avg_ttft_ms"] == 150.0
        assert d["p95_ttft_ms"] == 200.0
        assert d["total_tokens"] == 300
        assert d["throughput_tokens_s"] > 0
        assert "| 吞吐" in report.to_markdown()

    def test_failed_samples_excluded(self):
        report = BenchReport(
            model="m", base_url="http://x", concurrency=1, requests=2, max_tokens=256,
            samples=[
                SampleResult(ttft_ms=100, total_ms=1000, tokens=100, ok=True),
                SampleResult(ttft_ms=0, total_ms=500, tokens=0, ok=False, error="err"),
            ],
        )
        assert report.success_rate == 0.5
        assert report.total_tokens == 100


class TestRunBenchmark:
    def test_full_flow(self):
        with mock.patch("urllib.request.urlopen") as mock_open, mock.patch(
            "mxdeploy.bench.benchmark._sample_one"
        ) as mock_sample:
            # health check OK
            mock_open.return_value.__enter__.return_value.status = 200
            mock_open.return_value.__enter__.return_value.read.return_value = b'{"data":[{"id":"qwen"}]}'
            mock_sample.return_value = SampleResult(ttft_ms=50, total_ms=500, tokens=64)
            report = run_benchmark("http://127.0.0.1:8000", None, requests=3, concurrency=2, max_tokens=64)
            assert report.model == "qwen"
            assert len(report.samples) == 3
            assert report.success_rate == 1.0

    def test_on_progress_callback(self):
        """进度回调应随完成数递增，最终等于总请求数。"""
        with mock.patch("urllib.request.urlopen") as mock_open, mock.patch(
            "mxdeploy.bench.benchmark._sample_one"
        ) as mock_sample:
            mock_open.return_value.__enter__.return_value.status = 200
            mock_open.return_value.__enter__.return_value.read.return_value = b'{"data":[{"id":"qwen"}]}'
            mock_sample.return_value = SampleResult(ttft_ms=50, total_ms=500, tokens=64)

            calls = []

            def on_progress(done, total):
                calls.append((done, total))

            run_benchmark(
                "http://127.0.0.1:8000", None, requests=4, concurrency=2,
                max_tokens=64, on_progress=on_progress,
            )
            assert calls[-1] == (4, 4)
            assert [c[0] for c in calls] == sorted(c[0] for c in calls)

    def test_service_down(self):
        with mock.patch("urllib.request.urlopen", side_effect=ConnectionError("down")):
            try:
                run_benchmark("http://127.0.0.1:9999", None, requests=1, concurrency=1, max_tokens=64)
                assert False, "should raise"
            except RuntimeError as e:
                assert "不可达" in str(e)


class TestGetGpuMemory:
    def test_no_mx_smi(self):
        with mock.patch("shutil.which", return_value=None):
            assert _get_gpu_memory_mb() == 0

    def test_parse_kb(self):
        with mock.patch("shutil.which", return_value="/usr/bin/mx-smi"), mock.patch(
            "subprocess.run"
        ) as mock_run:
            mock_run.return_value.stdout = "vram used: 15703184 KB\n"
            assert _get_gpu_memory_mb() == 15335  # 15703184 // 1024
