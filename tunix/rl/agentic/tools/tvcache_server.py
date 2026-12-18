# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Discovery, pinned installation and lifecycle of the local TVCache server."""

from __future__ import annotations

import atexit
import hashlib
import logging
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# tvcache-rust listens on this port and does not accept --port.
_SERVER_PORT = 7878
_SERVER_MISSING = "tvcache server was not found"
_SERVER_INSTALL_HINT = (
    "enable_tool_cache=true needs the tvcache server, and Rust is not "
    "installed, so Tunix cannot build it. Install Rust, then rerun: "
    "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
)
_install_lock = threading.Lock()
_SERVER_START_ARGS = (
    "--eviction-policy=ttl_and_watermark",
    "--high-watermark-mb=1024",
    "--low-watermark-mb=768",
)

_server_lock = threading.Lock()
_server_process: subprocess.Popen[bytes] | None = None


def _is_executable(path: str) -> bool:
  return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def bundled_server_binary() -> str | None:
  """Returns a server binary placed beside this package, for this OS and CPU.

  Looks for a macOS arm64 or Linux x86-64 file under ``_tvcache_bin``.
  Returns None when that file is not part of this install.
  """
  machine = platform.machine().lower()
  if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
    name = "tvcache-darwin-arm64"
  elif sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
    name = "tvcache-linux-x86_64"
  else:
    return None
  path = os.path.join(os.path.dirname(__file__), "_tvcache_bin", name)
  if not os.path.isfile(path):
    return None
  if not os.access(path, os.X_OK):
    try:
      mode = os.stat(path).st_mode | 0o755
      os.chmod(path, mode)
    except OSError:
      return None
  return path if _is_executable(path) else None


def find_server_binary(binary: str | None = None) -> str:
  """Locates the tvcache server without building or downloading it.

  Search order: ``binary``, ``TVCACHE_BINARY``, ``<sys.prefix>/bin/tvcache``,
  ``tvcache`` on ``PATH``, the matching local build, then a bundled binary.

  Args:
    binary: Explicit path. When set but not executable, the search stops.

  Returns:
    An executable path.

  Raises:
    FileNotFoundError: If no executable server is found.
  """
  path = (binary or "").strip() or os.environ.get("TVCACHE_BINARY", "").strip()
  if path:
    if not _is_executable(path):
      raise FileNotFoundError(
          f"Configured tvcache path is not executable: {path}"
      )
    return path
  prefix_binary = os.path.join(sys.prefix, "bin", "tvcache")
  if _is_executable(prefix_binary):
    return prefix_binary
  found = shutil.which("tvcache")
  if found:
    return found
  cached = os.path.join(server_cache_dir(), "bin", "tvcache")
  if _is_executable(cached):
    return cached
  found = bundled_server_binary()
  if found:
    return found
  raise FileNotFoundError(_SERVER_MISSING)


_TOOLS = Path(__file__).parent


def server_cache_dir() -> str:
  revision = (_TOOLS / "tvcache.rev").read_text().strip()
  patch = hashlib.sha256((_TOOLS / "tvcache.patch").read_bytes()).hexdigest()
  root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
  return os.path.join(root, "tunix", "tvcache-rust", revision, patch)


def install_server_binary() -> str:
  """Builds the same revision as Docker, once per local cache directory."""
  with _install_lock:
    root = server_cache_dir()
    binary = os.path.join(root, "bin", "tvcache")
    if _is_executable(binary):
      return binary
    if shutil.which("cargo") is None:
      raise FileNotFoundError(_SERVER_INSTALL_HINT)
    try:
      subprocess.run(["sh", str(_TOOLS / "build_tvcache.sh"), root], check=True)
    except subprocess.CalledProcessError as exc:
      raise RuntimeError(
          "Building TVCache failed. Check Git and Rust or set TVCACHE_BINARY."
      ) from exc
    if not _is_executable(binary):
      raise RuntimeError(f"cargo install finished but {binary} is missing")
    return binary


def resolve_server_binary(binary: str | None = None) -> str:
  """Finds the tvcache server, building it on first use when it is missing.

  An explicit path or ``TVCACHE_BINARY`` that is not executable is an error.
  Tunix does not replace a path the user set.
  """
  try:
    return find_server_binary(binary)
  except FileNotFoundError:
    configured = (binary or "").strip() or os.environ.get(
        "TVCACHE_BINARY", ""
    ).strip()
    if configured:
      raise
    logger.info("tvcache server is not installed; building it")
    return install_server_binary()


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
  try:
    with socket.create_connection((host, port), timeout=0.2):
      return True
  except OSError:
    return False


def _stop_local_server() -> None:
  """Stops the server this process started. A reused server is left running."""
  global _server_process
  with _server_lock:
    proc, _server_process = _server_process, None
  if proc is not None and proc.poll() is None:
    proc.terminate()
    try:
      proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
      proc.kill()
      proc.wait(timeout=5)


def ensure_local_server(
    port: int = _SERVER_PORT,
    binary: str | None = None,
    log_path: str | None = None,
) -> None:
  """Starts the local tvcache server, or keeps one that is already listening.

  Idempotent for this process. A server that was already listening is reused
  and is not stopped at exit. A server this function starts is stopped at
  process exit.

  Args:
    port: Port to wait on. tvcache-rust always binds 7878.
    binary: Optional explicit server path. See ``find_server_binary``.
    log_path: Where to append the server's stdout and stderr.

  Raises:
    ValueError: If ``port`` is not 7878.
    FileNotFoundError: If the server cannot be found and Rust is not installed
      to build it.
    RuntimeError: If the server process exits before it listens.
    TimeoutError: If the port is still closed after about 30 seconds.
  """
  global _server_process
  if port != _SERVER_PORT:
    raise ValueError(f"tvcache-rust binds to {_SERVER_PORT}, got {port}")
  with _server_lock:
    if _port_open(port):
      return
    proc = _server_process
    log_path = log_path or os.path.join(
        tempfile.gettempdir(), "tunix-tvcache.log"
    )
    if proc is None or proc.poll() is not None:
      server = resolve_server_binary(binary)
      with open(log_path, "ab") as log:
        proc = subprocess.Popen(
            [server, *_SERVER_START_ARGS],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
      _server_process = proc
      atexit.register(_stop_local_server)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
      if proc.poll() is not None:
        _server_process = None
        raise RuntimeError(
            f"TVCache exited before listening on {port}. See {log_path}"
        )
      if _port_open(port):
        return
      time.sleep(0.1)
  _stop_local_server()
  raise TimeoutError(
      f"TVCache did not listen on {port} within 30s. See {log_path}"
  )


_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1", "0.0.0.0"})


def is_local_host(host: str | None) -> bool:
  """True when ``host`` is this machine, so the rollout may start the server.

  A name that does not resolve is remote. Kubernetes service names fail closed
  here, which is what a rollout Pod wants: it should not start a local server
  for a Service it cannot see yet.
  """
  if host is None:
    return True
  normalized = host.strip().lower()
  if normalized in _LOCAL_HOSTS:
    return True
  try:
    infos = socket.getaddrinfo(normalized, None)
  except socket.gaierror:
    return False
  local_ips = {"127.0.0.1", "::1"}
  try:
    for item in socket.getaddrinfo(socket.gethostname(), None):
      local_ips.add(item[4][0])
  except socket.gaierror:
    pass
  return any(item[4][0] in local_ips for item in infos)
