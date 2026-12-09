# -*- coding: utf-8 -*-
"""服务层：RagEngine 与 FastAPI 应用都放在这一层。

这一层只做"把长期资源管起来、把请求转给 qa/pipeline.py"，
不实现检索算法，也不定义 HTTP 状态码。
"""
