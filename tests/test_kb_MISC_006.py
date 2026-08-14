# -*- coding: utf-8 -*-
"""知识库规则 MISC-006 自动化测试（由 _kb_ingest.py 生成）。"""
from mxdeploy.knowledge.rules import get_by_id, diagnose


def test_rule_MISC_006_exists():
    entry = get_by_id("MISC-006")
    assert entry is not None, "规则 MISC-006 应存在"


def test_rule_MISC_006_matches():
    entry = get_by_id("MISC-006")
    assert entry is not None
    sample = 'mxcc not found while building kernel'
    assert entry.match(sample) is not None, "规则 MISC-006 应命中样例"


def test_rule_MISC_006_diagnose():
    hits = diagnose('mxcc not found while building kernel')
    assert any(h.entry.id == "MISC-006" for h in hits), "diagnose 应返回 MISC-006"
