"""测试用 handler（必须是可导入模块，spawn 子进程才能加载）。"""
import os


def crash(job, input_path, report):
    report(0.2, "about to die")
    os._exit(137)  # 模拟被 OOM killer 杀掉


def not_a_dict(job, input_path, report):
    return ["oops"]


def read_input(job, input_path, report):
    with open(input_path, "rb") as f:
        data = f.read()
    report(0.9, "read")
    return {"detected": {"bytes": len(data), "head": data[:4].decode("latin-1")},
            "inferred": {}, "opinion": {}}
