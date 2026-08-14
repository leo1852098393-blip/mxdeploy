# -*- coding: utf-8 -*-
"""知识库规则 MISC-007 自动化测试（由 _kb_ingest.py 生成）。"""
from mxdeploy.knowledge.rules import get_by_id, diagnose


def test_rule_MISC_007_exists():
    entry = get_by_id("MISC-007")
    assert entry is not None, "规则 MISC-007 应存在"


def test_rule_MISC_007_matches():
    entry = get_by_id("MISC-007")
    assert entry is not None
    sample = 'waiting for vllm_metax to stop'
    assert entry.match(sample) is not None, "规则 MISC-007 应命中样例"


def test_rule_MISC_007_diagnose():
    hits = diagnose('waiting for vllm_metax to stop')
    assert any(h.entry.id == "MISC-007" for h in hits), "diagnose 应返回 MISC-007"
