# -*- coding: utf-8 -*-
"""uvicorn 的加载入口：`uvicorn api.main:app --workers 1`。

Settings 在这里创建一次（`Settings.from_env()` 是全项目唯一的 RAG_* 读取点）；
`create_app()` 本身不碰磁盘、不连 Chroma，资源准备都在 lifespan 里。

必须单 worker：每个 worker 会各建一个 Engine、各打开一次 Chroma，多进程共用同一
数据目录未经验证；同一进程内的问答由应用级锁串行化。
"""
from __future__ import annotations

from api.app import create_app
from settings import Settings

#: ASGI 应用对象；`uvicorn api.main:app` 加载的就是它
app = create_app(Settings.from_env())
