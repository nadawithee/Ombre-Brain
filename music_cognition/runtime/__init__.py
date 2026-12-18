"""
music_cognition.runtime — Ombre Musical Cognition Engine 的运维/部署层
==========================================================

本包只负责「把计算密集任务从低内存 VPS 上搬走」这件事：

- ``queue_store``  : SQLite(WAL) 持久任务队列，带租约、心跳、重试、去重。
- ``gateway_app``  : 跑在 VPS 上的轻量 HTTP 网关（Starlette），接收任务、
                     暂存音频、给远端 worker 派发任务、回收结果。
- ``worker``       : 跑在算力机器（家里电脑 / 临时云主机 / 第二台 VPS）上的
                     拉取式 worker。只发出站请求，不需要公网端口。
- ``resources``    : cgroup / /proc 内存探测与内存护栏。
- ``handlers``     : 默认的轻量 handler（探测文件信息），真正的分析
                     handler 由音频分析模块通过 ``MUSIC_WORKER_HANDLER`` 注入。

设计约束：网关进程绝不 import librosa / essentia / torch 等重依赖，
见 ``resources.assert_lightweight_process``。
"""

__version__ = "0.1.0"
