"""llama-server 子进程管理 + OpenAI 兼容 HTTP 调用。

设计：
- LlamaServer 作为上下文管理器：进入时启动 llama-server 子进程并等 /health 就绪，
  退出时优雅关闭，确保模型加载只发生一次（per-combo）。
- chat_with_image() 走 /v1/chat/completions，多模态用 image_url(base64)。
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _wait_port_free(host: str, port: int, timeout: float = 5.0) -> None:
    """等待端口完全释放，避免下一次启动 bind 冲突。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return
            except OSError:
                time.sleep(0.2)


class LlamaServer:
    """启动一个 llama-server，待 /health 就绪后供调用，结束时关停。"""

    def __init__(
        self,
        binary: str,
        model_path: str,
        mmproj_path: str,
        host: str = "127.0.0.1",
        port: int = 8080,
        n_gpu_layers: int = 28,
        ctx_size: int = 4096,
        batch_size: int = 128,
        n_parallel: int = 1,
        cache_ram_mib: int = 0,
        extra_args: list[str] | None = None,
        log_path: str | Path | None = None,
        ready_timeout: float = 600.0,
    ) -> None:
        self.binary = os.path.expanduser(binary)
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.host = host
        self.port = port
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.batch_size = batch_size
        self.n_parallel = n_parallel
        self.cache_ram_mib = cache_ram_mib
        self.extra_args = list(extra_args or [])
        self.log_path = Path(log_path) if log_path else Path("llama_server.log")
        self.ready_timeout = ready_timeout
        self.proc: subprocess.Popen | None = None
        self._log_fp = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _build_cmd(self) -> list[str]:
        cmd = [
            self.binary,
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "-b", str(self.batch_size),
            "--parallel", str(self.n_parallel),
            "--cache-ram", str(self.cache_ram_mib),
            "--no-cache-prompt",
            "--host", self.host,
            "--port", str(self.port),
            "--reasoning", "off",
            "--no-webui",
        ]
        cmd.extend(self.extra_args)
        return cmd

    def start(self) -> None:
        if self.proc is not None:
            return
        if not Path(self.binary).exists():
            raise FileNotFoundError(f"llama-server 二进制不存在: {self.binary}")
        _wait_port_free(self.host, self.port, timeout=5.0)

        self._log_fp = open(self.log_path, "a", buffering=1)
        self._log_fp.write(f"\n\n===== {time.strftime('%F %T')} starting {self.model_path} =====\n")
        cmd = self._build_cmd()
        self._log_fp.write("CMD: " + " ".join(cmd) + "\n")
        self._log_fp.flush()

        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = time.time() + self.ready_timeout
        url = f"{self.base_url}/health"
        last_err: Exception | None = None
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server 启动失败 (退出码 {self.proc.returncode})，详见日志 {self.log_path}"
                )
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                last_err = e
            time.sleep(1.0)
        raise RuntimeError(
            f"llama-server 在 {self.ready_timeout}s 内未就绪 (last error: {last_err})，详见 {self.log_path}"
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        finally:
            self.proc = None
            if self._log_fp is not None:
                try:
                    self._log_fp.close()
                finally:
                    self._log_fp = None
            _wait_port_free(self.host, self.port, timeout=10.0)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_alive(self) -> bool:
        """检测进程是否仍在；若已死则尝试重启一次，返回是否就绪。"""
        if self.is_alive():
            return True
        print(
            f"  [LlamaServer] process died (exit={self.proc.returncode if self.proc else 'n/a'}), "
            f"restarting (log: {self.log_path})",
            file=sys.stderr,
        )
        self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            finally:
                self._log_fp = None
        _wait_port_free(self.host, self.port, timeout=10.0)
        try:
            self.start()
            return True
        except Exception as e:
            print(f"  [LlamaServer] restart failed: {e}", file=sys.stderr)
            return False

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _image_to_data_url(img_path: str) -> str:
    ext = Path(img_path).suffix.lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "gif": "gif"}.get(ext, "jpeg")
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def chat_with_image(
    base_url: str,
    img_path: str,
    prompt_text: str,
    sampling_params: dict,
    timeout: float = 120.0,
) -> str:
    """调用 /v1/chat/completions，返回 message.content 字符串（出错时返回空串）。"""
    payload = {
        "model": "qwen3.5-2b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(img_path)}},
                ],
            }
        ],
        "temperature": sampling_params["temperature"],
        "top_p": sampling_params["top_p"],
        "top_k": sampling_params["top_k"],
        "presence_penalty": sampling_params["presence_penalty"],
        "max_tokens": sampling_params["max_tokens"],
        "cache_prompt": False,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        print(f"  HTTP {e.code} from llama-server: {body}", file=sys.stderr)
        return ""
    except Exception as e:
        print(f"  llama-server request failed: {e}", file=sys.stderr)
        return ""


def chat_with_image_resilient(
    server: "LlamaServer",
    img_path: str,
    prompt_text: str,
    sampling_params: dict,
    timeout: float = 120.0,
    max_retries: int = 2,
) -> str:
    """带重试 + 进程自愈的 chat_with_image。

    策略：
    - 每次请求前调 ensure_alive()，进程没了就重启。
    - 请求空串时短暂等待后重试，最多 max_retries 次。
    """
    for attempt in range(max_retries + 1):
        if not server.ensure_alive():
            time.sleep(2.0)
            continue
        result = chat_with_image(
            server.base_url, img_path, prompt_text, sampling_params, timeout=timeout,
        )
        if result:
            return result
        if attempt < max_retries:
            time.sleep(1.0)
    return ""
