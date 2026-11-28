"""mxdeploy 安装入口（兼容旧版 setuptools）。

新环境请直接使用 pyproject.toml（PEP 621）；本文件仅用于兼容
setuptools<61 且 pip 关闭 build isolation 的国产算力镜像环境，
避免构建出名为 UNKNOWN-0.0.0 的空 wheel。

元数据统一从 pyproject.toml 读取，避免两处维护不一致。
"""

from setuptools import setup

setup()
