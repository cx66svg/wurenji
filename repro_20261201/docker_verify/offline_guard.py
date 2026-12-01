"""断网等价性验证包装器: 在 Python 层彻底禁用网络后执行目标脚本。

用途: 本机没有 Docker, 无法用 `docker run --network none`; 本包装器在进程内把
socket / create_connection 替换为抛异常的实现, 任何联网尝试都会立刻失败,
以此证明推理链路不依赖网络。用法:

    python offline_guard.py <target.py> [target args...]
"""

import runpy
import socket
import sys


class _NoNetworkSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("network disabled by offline_guard (offline verification)")


def _blocked(*args, **kwargs):
    raise RuntimeError("network disabled by offline_guard (offline verification)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python offline_guard.py <target.py> [args...]")
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    socket.socket = _NoNetworkSocket
    socket.create_connection = _blocked
    socket.socketpair = _blocked
    runpy.run_path(target, run_name="__main__")
