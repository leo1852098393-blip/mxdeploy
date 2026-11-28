"""打包元数据一致性测试。

背景：部分国产算力镜像的 pip 关闭了 build isolation，会用系统自带的旧版
setuptools 构建，此时 pyproject.toml 的 [project]（PEP 621）不被识别，
需要 setup.cfg 提供等价元数据。两处一旦漂移，就会出现版本不一致、
或旧环境构建出 UNKNOWN-0.0.0 空包的问题。

本文件确保两处元数据始终保持一致。
"""

from __future__ import annotations

import configparser
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
SETUP_CFG = ROOT / "setup.cfg"


def _read_pyproject_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


def _pyproject_field(name: str) -> str:
    """从 pyproject.toml 提取 [project] 下的标量字段。"""
    text = _read_pyproject_text()
    match = re.search(rf"^{re.escape(name)}\s*=\s*\"([^\"]*)\"", text, re.MULTILINE)
    assert match, f"pyproject.toml 缺少 {name}"
    return match.group(1)


def _cfg() -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read(SETUP_CFG, encoding="utf-8")
    return parser


class TestMetadataFiles:
    def test_both_files_exist(self):
        assert PYPROJECT.exists()
        assert SETUP_CFG.exists()

    def test_setup_py_exists_for_legacy_toolchain(self):
        # 旧环境走 setup.py + setup.cfg，需要 setup.py 存在
        assert (ROOT / "setup.py").exists()


class TestVersionConsistency:
    def test_version_matches(self):
        cfg = _cfg()
        assert cfg["metadata"]["version"] == _pyproject_field("version")

    def test_version_is_semver(self):
        version = _pyproject_field("version")
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"版本号格式不规范: {version}"

    def test_package_init_matches(self):
        # mxdeploy/__init__.py 的 __version__ 必须与打包版本一致
        init = (ROOT / "mxdeploy" / "__init__.py").read_text(encoding="utf-8")
        match = re.search(r'__version__\s*=\s*"([^"]+)"', init)
        assert match, "mxdeploy/__init__.py 未定义 __version__"
        assert match.group(1) == _pyproject_field("version")


class TestFieldConsistency:
    def test_name_matches(self):
        assert _cfg()["metadata"]["name"] == _pyproject_field("name")

    def test_description_matches(self):
        assert _cfg()["metadata"]["description"] == _pyproject_field("description")

    def test_author_matches(self):
        cfg = _cfg()
        pyproject_text = _read_pyproject_text()
        author_match = re.search(r'authors\s*=\s*\[\{\s*name\s*=\s*"([^"]+)"', pyproject_text)
        assert author_match
        assert cfg["metadata"]["author"] == author_match.group(1)

    def test_console_script_matches(self):
        cfg = _cfg()
        scripts = cfg["options.entry_points"]["console_scripts"]
        assert "mxdeploy = mxdeploy.cli:app" in scripts

    def test_install_requires_match(self):
        cfg = _cfg()
        cfg_requires = [
            line.strip()
            for line in cfg["options"]["install_requires"].strip().splitlines()
            if line.strip()
        ]
        pyproject_text = _read_pyproject_text()
        block = re.search(r"^dependencies\s*=\s*\[(.*?)\]", pyproject_text, re.MULTILINE | re.DOTALL)
        assert block, "pyproject.toml 缺少 dependencies"
        pyproject_requires = [
            m.group(1) for m in re.finditer(r'"([^"]+)"', block.group(1))
        ]
        assert sorted(cfg_requires) == sorted(pyproject_requires)

    def test_dev_extra_matches(self):
        cfg = _cfg()
        cfg_dev = [
            line.strip()
            for line in cfg["options.extras_require"]["dev"].strip().splitlines()
            if line.strip()
        ]
        pyproject_text = _read_pyproject_text()
        block = re.search(
            r"^dev\s*=\s*\[(.*?)\]", pyproject_text, re.MULTILINE | re.DOTALL
        )
        assert block, "pyproject.toml 缺少 dev 可选依赖"
        pyproject_dev = [m.group(1) for m in re.finditer(r'"([^"]+)"', block.group(1))]
        assert sorted(cfg_dev) == sorted(pyproject_dev)


class TestPackageDiscovery:
    def test_setup_cfg_includes_all_subpackages(self):
        cfg = _cfg()
        includes = [
            line.strip()
            for line in cfg["options.packages.find"]["include"].strip().splitlines()
            if line.strip()
        ]
        assert "mxdeploy" in includes
        # 允许 mxdeploy.* 通配（覆盖全部子包），也允许逐个列出
        if "mxdeploy.*" not in includes:
            for sub in ("bench", "deploy", "doctor", "envcheck", "knowledge"):
                assert f"mxdeploy.{sub}" in includes

    def test_every_subpackage_has_init(self):
        for sub in ("bench", "deploy", "doctor", "envcheck", "knowledge"):
            assert (ROOT / "mxdeploy" / sub / "__init__.py").exists()
