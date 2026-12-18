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

"""TVCache adapter for Tunix agentic environments.

Provides an opt-in bridge from Tunix tool / sandbox calls to the ``tvclient``
``TvcacheToolExecutor``. ``tvclient`` is imported lazily so Tunix still
imports without the optional ``tvcache`` extra installed.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import dataclasses
import enum
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Any

from tunix.rl.agentic.tools import base_tool
from tunix.rl.agentic.tools import tool_cache
from tunix.rl.agentic.tools import tvcache_server

# Preserve public entry points used by launchers, notebooks and custom tools.
bundled_server_binary = tvcache_server.bundled_server_binary
ensure_local_server = tvcache_server.ensure_local_server
find_server_binary = tvcache_server.find_server_binary
install_server_binary = tvcache_server.install_server_binary
is_local_host = tvcache_server.is_local_host
resolve_server_binary = tvcache_server.resolve_server_binary
server_cache_dir = tvcache_server.server_cache_dir
make_cached_tool_call = tool_cache.make_cached_tool_call
make_tool_call = tool_cache.make_tool_call

logger = logging.getLogger(__name__)

_TVCACHE_INSTALL_HINT = (
    "TVCache support requires the optional tvclient package. "
    "Install it with: pip install 'google-tunix[tvcache]'"
)

# Module-level snapshot store for InMemoryToolSandbox (single-process only).
_IN_MEMORY_SNAPSHOTS: dict[str, dict[str, Any]] = {}
_IN_MEMORY_LOCK = threading.Lock()

_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()

# Shared pool for blocking sandbox work (RepoEnv.step, Docker commit, tools).
# Sized to rollout max_concurrency so concurrent episodes do not serialize.
_DEFAULT_MAX_WORKERS = 256
_thread_pool: concurrent.futures.ThreadPoolExecutor | None = None
_thread_pool_lock = threading.Lock()
_thread_pool_max_workers = _DEFAULT_MAX_WORKERS

# Threshold large enough that SnapshotPolicy.should_snapshot() never fires.
_VALUE_ONLY_THRESHOLD_SECONDS = 1e18


def _require_tvclient():
  """Imports tvclient or raises a clear InstallError."""
  try:
    import tvclient  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise ImportError(_TVCACHE_INSTALL_HINT) from e
  return tvclient


def configure_thread_pool(max_workers: int) -> None:
  """Sizes the shared sandbox thread pool (call once from the rollout node)."""
  global _thread_pool, _thread_pool_max_workers
  if max_workers <= 0:
    raise ValueError(f"max_workers must be positive, got {max_workers}")
  with _thread_pool_lock:
    _thread_pool_max_workers = max_workers
    if _thread_pool is not None:
      _thread_pool.shutdown(wait=False)
      _thread_pool = None


def _get_thread_pool() -> concurrent.futures.ThreadPoolExecutor:
  """Returns the process-wide pool used to offload blocking sandbox work."""
  global _thread_pool
  with _thread_pool_lock:
    if _thread_pool is None:
      _thread_pool = concurrent.futures.ThreadPoolExecutor(
          max_workers=_thread_pool_max_workers,
          thread_name_prefix="tunix-tvcache",
      )
    return _thread_pool


def _submit(coro: Any) -> concurrent.futures.Future[Any]:
  """Schedules a coroutine on the process-wide TVCache loop.

  ``TrajectoryCollectEngine`` calls the synchronous ``env.step`` from a worker
  thread, so the async tvclient executor needs a loop of its own.
  """
  global _loop
  with _loop_lock:
    if _loop is None:
      loop = asyncio.new_event_loop()

      def _thread() -> None:
        asyncio.set_event_loop(loop)
        loop.run_forever()

      threading.Thread(
          target=_thread, name="tunix-tvcache-loop", daemon=True
      ).start()
      _loop = loop
    loop = _loop
  return asyncio.run_coroutine_threadsafe(coro, loop)


def _run(coro: Any, timeout: float | None = None) -> Any:
  return _submit(coro).result(timeout=timeout)


async def run_in_tvcache_executor(fn, /, *args, **kwargs) -> Any:
  """Runs a blocking callable on the shared TVCache thread pool."""
  loop = asyncio.get_running_loop()
  return await loop.run_in_executor(
      _get_thread_pool(), lambda: fn(*args, **kwargs)
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class TvcacheConfig:
  """Configuration for enabling TVCache on a tool-using environment.

  Attributes:
    host: TVCache server hostname.
    port: TVCache server port.
    sandbox_class: Dotted path to a sandbox class constructed as
      ``(task_name, env_id)`` with ``start``, ``fork``, ``execute``, and
      ``stop``.
    task_id_key: Optional key in the task dict whose value is the cache
      ``task_id``. When None, the task id is a sha256 of the task JSON.
    snapshot: When False (default), value-only mode: hits skip execution and
      misses fast-forward the live sandbox, but tvclient never forks. When
      True, adaptive snapshotting is enabled (requires a fork-capable sandbox).
      Recovery after a cache error runs only when this is False.
    namespace: Run id that prefixes every cache key. Empty uses a per-process
      id, so a notebook does not share keys with another process.
    rpc_timeout_s: Timeout for one cache RPC after the connection is up.
    connect_timeout_s: Timeout for the episode's connect attempt.
    connect_retry_after_s: After a failed connect, later episodes in this
      process skip the attempt until this many seconds have passed.
  """

  host: str = "127.0.0.1"
  port: int = 7878
  sandbox_class: str = "tunix.rl.agentic.tools.tvcache.InMemoryToolSandbox"
  task_id_key: str | None = None
  snapshot: bool = False
  namespace: str = ""
  rpc_timeout_s: float = 5.0
  connect_timeout_s: float = 2.0
  connect_retry_after_s: float = 60.0

  def open_episode(
      self,
      task: Mapping[str, Any],
      *,
      extra: Mapping[str, Any] | None = None,
      default_key: str | None = None,
      sandbox_cls: type | None = None,
  ) -> TvcacheBridge:
    """Scopes the cache to a task and its execution settings."""
    key = cache_task_id(
        self.namespace, task, extra, task_id_key=self.task_id_key or default_key
    )
    if sandbox_cls is None:
      return TvcacheBridge(self, key)
    bridge = TvcacheBridge(self, key, sandbox_cls=sandbox_cls)
    bridge.preconnect()
    return bridge


def default_config() -> TvcacheConfig:
  """Returns cache settings a user does not have to fill in."""
  return TvcacheConfig()


def accepts_tool_cache(env_cls: type) -> bool:
  """Returns whether `env_cls` can use a TVCache config.

  True when `env_cls` or one of its bases names a ``tvcache`` argument.
  A subclass that only has ``**kwargs`` still counts when it forwards them
  to such a base, as ``DeepSWEEnv`` does for ``SWEEnv``. An environment that
  never names ``tvcache``, such as ``GSM8KEnv``, returns False.

  Args:
    env_cls: Environment class the rollout worker will construct.
  """
  for klass in getattr(env_cls, "__mro__", ()):
    init = klass.__dict__.get("__init__")
    if init is None:
      continue
    try:
      parameters = inspect.signature(init).parameters
    except (TypeError, ValueError):
      continue
    if "tvcache" in parameters:
      return True
  return False


def task_id_for(task: Mapping[str, Any], task_id_key: str | None) -> str:
  """Derives a stable TVCache task id from the episode task dict."""
  if task_id_key is not None:
    if task_id_key not in task:
      raise KeyError(
          f"tvcache task_id_key {task_id_key!r} not found in task keys "
          f"{sorted(task.keys())}"
      )
    return str(task[task_id_key])
  payload = json.dumps(dict(task), sort_keys=True, default=str)
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Notebooks have no launcher run id. One id per process keeps their keys
# off any other process's cache entries.
_PROCESS_NAMESPACE = f"local-{uuid.uuid4().hex}"


def cache_task_id(
    namespace: str | None,
    task: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
    *,
    task_id_key: str | None = None,
) -> str:
  """Returns ``<namespace>/<sha256>`` for one episode's cache identity.

  ``task_id_key`` still selects the task part, via :func:`task_id_for`.
  ``extra`` carries whatever else would make a cached value wrong to reuse,
  such as the sandbox image and the grading settings. An empty namespace
  uses a per-process id.
  """
  identity: dict[str, Any] = {"task": task_id_for(task, task_id_key)}
  if extra:
    identity["extra"] = json.loads(
        json.dumps(dict(extra), sort_keys=True, default=str)
    )
  digest = hashlib.sha256(
      json.dumps(identity, sort_keys=True, default=str).encode("utf-8")
  ).hexdigest()
  scope = (namespace or "").strip() or _PROCESS_NAMESPACE
  return f"{scope}/{digest}"


class CacheUnavailable(Exception):
  """A TVCache RPC failed. The sandbox may still hold a usable workspace."""


class _CallState(enum.Enum):
  NOT_STARTED = "not_started"
  STARTED = "started"
  COMPLETED = "completed"
  RAISED = "raised"


@dataclasses.dataclass
class _CacheStats:
  """Counters one episode reports through ``tool_cache_stats``."""

  hits: int = 0
  misses: int = 0
  fallback_completed: int = 0
  fallback_not_started: int = 0
  fallback_error: int = 0
  connect_skipped: int = 0
  bypassed: int = 0
  grading_hit: int = 0

  def as_dict(self) -> dict[str, int]:
    return vars(self).copy()


class _CallTracker:
  """Records whether the current call has run inside ``sandbox.execute``."""

  def __init__(self) -> None:
    self.current: Any = None
    self.expect_test = False
    self.state = _CallState.NOT_STARTED
    self.output: str | None = None

  def begin(self, tool_call: Any, *, expect_test: bool = False) -> None:
    self.current = tool_call
    self.expect_test = expect_test
    self.state = _CallState.NOT_STARTED
    self.output = None

  def matches(self, tool_call: Any) -> bool:
    if self.current is not None and tool_call is self.current:
      return True
    return self.expect_test and is_test_tool_call(tool_call)

  def mark_started(self) -> None:
    self.state = _CallState.STARTED
    self.output = None

  def mark_completed(self, output: str) -> None:
    self.state = _CallState.COMPLETED
    self.output = output

  def mark_raised(self) -> None:
    self.state = _CallState.RAISED
    self.output = None


def _tracked(sandbox_cls: type, tracker: _CallTracker) -> type:
  """Returns a sandbox subclass that updates ``tracker`` for the current call.

  Replay executes the history objects, not the object the bridge passed in, so
  identity tells them apart. ``test()`` builds its own ``TestToolCall``, so
  that path matches with :func:`is_test_tool_call`. A ``CacheUnavailable``
  raised from ``execute`` leaves the state at ``STARTED``: the call's outcome
  is unknown.
  """

  class TrackedSandbox(sandbox_cls):
    """Sandbox whose ``execute`` reports the current call to ``tracker``."""

    async def execute(self, tool_call: Any) -> str:
      current = tracker.matches(tool_call)
      if current:
        tracker.mark_started()
      try:
        value = await super().execute(tool_call)
      except CacheUnavailable:
        raise
      except Exception:
        if current:
          tracker.mark_raised()
        raise
      if current:
        tracker.mark_completed(value)
      return value

  TrackedSandbox.__name__ = f"Tracked{sandbox_cls.__name__}"
  return TrackedSandbox


def _call_mutates(tool_call: Any) -> bool:
  will_mutate = getattr(tool_call, "will_mutate_state", None)
  if not callable(will_mutate):
    return True
  return bool(will_mutate())


def _call_serialize(tool_call: Any) -> str:
  return str(tool_call.serialize())


async def _stop_sandbox(sandbox: Any) -> None:
  if sandbox is None:
    return
  try:
    await sandbox.stop()
  except Exception:  # pylint: disable=broad-exception-caught
    logger.debug("Failed to stop TVCache sandbox", exc_info=True)


class _WorkspaceRecovery:
  """Rebuilds a sandbox from the episode's mutating calls, without the server.

  The caller owns the sandbox this returns. A sandbox this class stops is not
  returned.
  """

  @staticmethod
  async def catch_up(
      sandbox: Any,
      applied: list[str],
      history: list[Any],
      sandbox_cls: type,
      task_name: str,
  ) -> Any:
    """Replays mutating calls missing from ``applied`` and returns the sandbox.

    ``applied`` is the executor's ``sandbox_history``: serialized mutating
    calls already executed. When it is a prefix of the episode chain, that
    sandbox is kept. Otherwise it is stopped and a fresh one is started.
    """
    mutating = [call for call in history if _call_mutates(call)]
    serialized = [_call_serialize(call) for call in mutating]
    applied_list = list(applied)
    reusable = (
        sandbox is not None and serialized[: len(applied_list)] == applied_list
    )
    if not reusable:
      await _stop_sandbox(sandbox)
      sandbox = sandbox_cls(task_name=task_name)
      try:
        await sandbox.start()
      except Exception:
        await _stop_sandbox(sandbox)
        raise
      start_index = 0
    else:
      start_index = len(applied_list)
    try:
      for call in mutating[start_index:]:
        await sandbox.execute(call)
    except Exception:
      await _stop_sandbox(sandbox)
      raise
    return sandbox


def _cache_error_types(tvclient: Any) -> tuple[type[BaseException], ...]:
  types: list[type[BaseException]] = [
      OSError,
      EOFError,
      asyncio.IncompleteReadError,
      asyncio.TimeoutError,
      CacheUnavailable,
  ]
  server_error = getattr(tvclient, "TVCacheServerError", None)
  if isinstance(server_error, type):
    types.append(server_error)
  return tuple(types)


class _ExecutorAdapter:
  """The only code that reads tvclient executor internals.

  Pinned to tvclient ``45d8c7d``. Contract tests lock these facts in:

  * ``lookup_or_execute`` runs the same current-call object the bridge passed.
  * ``sandbox_history`` is updated before ``insert``.
  * A failed ``insert`` leaves ``rollout_sandbox`` in place. ``snapshot: true``
    forks before ``insert``, so recovery stays off on that path.
  * ``TVCacheClient`` is created in ``TvcacheToolExecutor.__init__``.
    ``SnapshotPolicy`` keeps its own reference, so this adapter does not
    replace the client object on the production path. It classifies errors at
    this boundary instead.
  """

  def __init__(
      self,
      config: TvcacheConfig,
      task_id: str,
      sandbox_cls: type,
      tracker: _CallTracker,
      stats: _CacheStats,
      fork_bank: Any | None = None,
  ):
    tvclient = _require_tvclient()
    self._tvclient = tvclient
    self._config = config
    self._tracker = tracker
    self._stats = stats
    self._dialing: asyncio.Task[Any] | None = None
    self._error_types = _cache_error_types(tvclient)
    adaptive = bool(config.snapshot)
    fixed_threshold = 0.0 if adaptive else _VALUE_ONLY_THRESHOLD_SECONDS
    self.executor = tvclient.TvcacheToolExecutor(
        sandbox_cls,
        tool_cache.CachedToolCall,
        task_id,
        host=config.host,
        port=int(config.port),
        adaptive=adaptive,
        fixed_threshold_seconds=fixed_threshold,
    )
    if fork_bank is not None:
      self.executor.set_fork_bank(fork_bank)
    self.executor.client.retries = 0
    self.executor.client.timeout = float(config.rpc_timeout_s)

  async def connect(self) -> None:
    self.executor.client.timeout = float(self._config.connect_timeout_s)
    self._dialing = asyncio.current_task()
    try:
      await self.executor.__aenter__()
    finally:
      self._dialing = None
      self.executor.client.timeout = float(self._config.rpc_timeout_s)

  def _translate(self, exc: BaseException) -> None:
    if self._tracker.state is _CallState.RAISED:
      raise exc
    if isinstance(exc, self._error_types):
      if isinstance(exc, CacheUnavailable):
        raise exc
      raise CacheUnavailable(str(exc)) from exc
    raise exc

  async def execute(self, history: list[Any], *, grading: bool) -> str:
    try:
      if grading:
        value = await self.executor.test(history)
      else:
        value = await self.executor.lookup_or_execute(history)
    except Exception as exc:
      if self._tracker.state is not _CallState.NOT_STARTED:
        self._stats.misses += 1
      if not self._config.snapshot:
        self._translate(exc)
      raise
    # A successful lookup that skipped the current sandbox call was a hit.
    # Replay of older mutations does not advance this call's tracker.
    if self._tracker.state is _CallState.NOT_STARTED:
      self._stats.hits += 1
      self._stats.grading_hit += int(grading)
    else:
      self._stats.misses += 1
    return value

  async def independent_reads(
      self,
      task_id: str,
      history: list[Any],
      calls: list[tool_cache.CachedToolCall],
      *,
      connected: bool,
  ) -> tuple[list[str], bool]:
    """Serialize RPCs on tvclient's single stream, overlap only pure tool work."""
    client = self.executor.client
    prefix = [call.serialize() for call in history]
    hits = {}
    missing = []
    for index, call in enumerate(calls):
      path = [*prefix, call.serialize()]
      if connected:
        try:
          async with await client.find(task_id, path) as found:
            if found.value is not None:
              self._stats.hits += 1
              hits[index] = found.value
            else:
              self._stats.misses += 1
        except self._error_types:
          self._stats.fallback_not_started += 1
          connected = False
      if index not in hits:
        missing.append((index, path, call))

    async def run(call):
      start = time.monotonic()
      value = await run_in_tvcache_executor(_run_tool, None, call)
      return value, int((time.monotonic() - start) * 1000)

    results = await asyncio.gather(*(run(call) for _, _, call in missing))
    for (index, path, _), (value, ms) in zip(missing, results, strict=True):
      hits[index] = value
      if connected and not value.startswith("Failed to execute"):
        try:
          await client.insert(task_id, path, value, None, runtime=ms)
        except self._error_types:
          self._stats.fallback_completed += 1
          connected = False
    return [hits[i] for i in range(len(calls))], connected

  def test_call(self) -> Any:
    return self._tvclient.TestToolCall("")

  def release_sandbox(self) -> tuple[Any, list[str]]:
    """Hands the live sandbox to the caller and forgets it on the executor."""
    executor = self.executor
    sandbox = executor.rollout_sandbox
    applied = list(executor.sandbox_history)
    executor.rollout_sandbox = None
    executor.sandbox_history = []
    return sandbox, applied

  async def close(self) -> None:
    # Cancelling a thread-safe future only requests cancellation on the loop.
    # Wait for the socket setup to unwind before closing its owner.
    if self._dialing is not None:
      await asyncio.gather(self._dialing, return_exceptions=True)
    await self.executor.close()


_connect_state_lock = threading.Lock()
_connect_unavailable_until = 0.0
_connect_down = False


def reset_connect_backoff_for_test() -> None:
  """Clears the process-wide connect backoff. Tests call this."""
  global _connect_unavailable_until, _connect_down
  with _connect_state_lock:
    _connect_unavailable_until = 0.0
    _connect_down = False


def _connect_suppressed() -> bool:
  with _connect_state_lock:
    return time.monotonic() < _connect_unavailable_until


def _note_connect_failure(config: TvcacheConfig) -> None:
  global _connect_unavailable_until, _connect_down
  with _connect_state_lock:
    _connect_unavailable_until = time.monotonic() + float(
        config.connect_retry_after_s
    )
    if _connect_down:
      return
    _connect_down = True
  logger.warning(
      "TVCache unavailable at %s:%s; running uncached",
      config.host,
      config.port,
  )


def _note_connect_success() -> None:
  global _connect_down
  with _connect_state_lock:
    if not _connect_down:
      return
    _connect_down = False
    _connect_unavailable_until = 0.0
  logger.warning("TVCache reachable again")


def is_test_tool_call(tool_call: Any) -> bool:
  """True when ``tool_call`` is tvclient's terminal TestToolCall sentinel."""
  to_dict = getattr(tool_call, "to_dict", None)
  if to_dict is None:
    return False
  try:
    payload = to_dict()
  except Exception:  # pylint: disable=broad-exception-caught
    return False
  return (
      isinstance(payload, Mapping)
      and payload.get("TV_CACHE_TOOL_TYPE") == "TESTING TOOL"
  )


class _ToolFailure(str):
  """tvclient skips this failure prefix. Expose normal ToolManager text."""


def _run_tool(sandbox: Any, call: Any) -> str:
  tool = call.payload
  try:
    output = tool.apply_in_sandbox(sandbox, **call.arguments)
    if not isinstance(output, base_tool.ToolOutput):
      raise TypeError(
          f"apply_in_sandbox must return ToolOutput; got {type(output)!r}"
      )
    if output.error:
      return _ToolFailure(f"Failed to execute: {output.error}")
    return str(output)
  except Exception as exc:
    if type(tool).apply_in_sandbox is not base_tool.BaseTool.apply_in_sandbox:
      raise  # A custom sandbox may have been left in an unknown state.
    return _ToolFailure(f"Failed to execute: {type(exc).__name__}: {exc}")


def _tool_result(value: str) -> str:
  if isinstance(value, _ToolFailure):
    return "Error: " + value.removeprefix("Failed to execute: ")
  return value


def _independent(call: tool_cache.CachedToolCall) -> bool:
  # A read-only operation can still depend on earlier sandbox mutations.
  return (
      not call.mutates
      and isinstance(call.payload, base_tool.BaseTool)
      and type(call.payload).apply_in_sandbox
      is base_tool.BaseTool.apply_in_sandbox
  )


class InMemoryToolSandbox:
  """In-process sandbox with deepcopy snapshots for tests and examples.

  A user sandbox is any class constructed as ``(task_name, env_id)`` that
  implements ``start``, ``fork``, ``execute``, and ``stop``. This one keeps
  snapshots in a process-local dict. Blocking tool work is offloaded to the
  shared TVCache thread pool so concurrent episodes do not serialize on the
  asyncio loop.
  """

  def __init__(self, task_name: str, env_id: str | None = None):
    self.task_name = task_name
    self.env_id = env_id
    self.state: dict[str, Any] = {}

  def get_id(self) -> str | None:
    return self.env_id

  async def start(self) -> None:
    """Boots a fresh sandbox or restores a snapshot handle."""
    await run_in_tvcache_executor(self._start_sync)

  def _start_sync(self) -> None:
    if self.env_id is None:
      self.env_id = f"live-{uuid.uuid4().hex}"
      self.state = {}
      return
    with _IN_MEMORY_LOCK:
      if self.env_id not in _IN_MEMORY_SNAPSHOTS:
        raise KeyError(
            f"InMemoryToolSandbox snapshot {self.env_id!r} not found"
        )
      self.state = copy.deepcopy(_IN_MEMORY_SNAPSHOTS[self.env_id])
    # Restore produces a new live id; the snapshot handle remains reusable.
    self.env_id = f"live-{uuid.uuid4().hex}"

  async def fork(self) -> InMemoryToolSandbox:
    """Snapshots this live sandbox into a cold handle."""
    return await run_in_tvcache_executor(self._fork_sync)

  def _fork_sync(self) -> InMemoryToolSandbox:
    handle_id = f"snap-{uuid.uuid4().hex}"
    with _IN_MEMORY_LOCK:
      _IN_MEMORY_SNAPSHOTS[handle_id] = copy.deepcopy(self.state)
    return InMemoryToolSandbox(task_name=self.task_name, env_id=handle_id)

  async def execute(self, tool_call: Any) -> str:
    """Runs one Tunix tool call and returns a string for the cache."""
    return await run_in_tvcache_executor(self._execute_sync, tool_call)

  def _execute_sync(self, tool_call: Any) -> str:
    if is_test_tool_call(tool_call):
      return str(self.state.get("_reward", 0.0))
    tool = getattr(tool_call, "payload", None)
    if tool is None:
      raise TypeError(
          "InMemoryToolSandbox.execute expects a CachedToolCall with a "
          f"`.payload` tool; got {type(tool_call)!r}"
      )
    return _run_tool(self, tool_call)

  async def stop(self) -> None:
    """Deletes this sandbox or snapshot from the in-memory store."""
    await run_in_tvcache_executor(self._stop_sync)

  def _stop_sync(self) -> None:
    if self.env_id is None:
      return
    with _IN_MEMORY_LOCK:
      _IN_MEMORY_SNAPSHOTS.pop(self.env_id, None)
    self.env_id = None
    self.state = {}


def _sandbox_class(path: str) -> type:
  module, name = path.rsplit(".", 1)
  return getattr(importlib.import_module(module), name)


async def drain_snapshots(
    config: Mapping[str, Any], stop: asyncio.Event
) -> None:
  """Owns the optional tvclient snapshot manager for one rollout worker."""
  manager = _require_tvclient().SandboxManager(
      _sandbox_class(config["sandbox_class"]),
      host=str(config["host"]),
      port=int(config["port"]),
  )
  try:
    await manager.client.connect()
    await manager.run_drain_loop(interval_seconds=5.0, stop_event=stop)
  finally:
    await manager.close()


class TvcacheBridge:
  """Owns one TvcacheToolExecutor and the call history for a single episode.

  With ``snapshot: false``, a cache error falls open: a finished command's
  output is returned, a command that has not started is run once after the
  workspace is caught up, and an uncertain or failed recovery ends the
  episode. The episode then stays uncached. ``snapshot: true`` keeps today's
  path, except a failed connect still runs the episode uncached.
  """

  def __init__(
      self,
      config: TvcacheConfig,
      task_id: str,
      *,
      sandbox_cls: type | None = None,
      fork_bank: Any | None = None,
  ):
    """Creates a bridge for one episode.

    Args:
      config: TVCache connection / policy settings.
      task_id: Cache namespace (shared across GRPO samples of the same task).
      sandbox_cls: Optional sandbox class object. When set, skips importing
        ``config.sandbox_class``. DeepSWE passes a per-episode bound class so
        concurrent samples that share ``task_id`` do not race.
      fork_bank: Optional worker-owned tvclient fork generator.
    """
    if sandbox_cls is None:
      sandbox_cls = _sandbox_class(config.sandbox_class)
    self._config = config
    self._task_id = task_id
    self._sandbox_cls = sandbox_cls
    self._history: list[Any] = []
    self._stats = _CacheStats()
    self._tracker = _CallTracker()
    self._adapter = _ExecutorAdapter(
        config,
        task_id,
        _tracked(sandbox_cls, self._tracker),
        self._tracker,
        self._stats,
        fork_bank=fork_bank,
    )
    self._connected = False
    self._connecting: concurrent.futures.Future[None] | None = None
    self._bypass_sandbox: Any = None
    self._lock = threading.Lock()

  def stats(self) -> dict[str, int]:
    """Returns a copy of this episode's cache counters."""
    return self._stats.as_dict()

  async def _start_fresh(self) -> Any:
    return await _WorkspaceRecovery.catch_up(
        None, [], [], self._sandbox_cls, self._task_id
    )

  def _enter_bypass(self, sandbox: Any) -> None:
    self._bypass_sandbox = sandbox
    self._stats.bypassed = 1

  def preconnect(self) -> None:
    """Overlap DNS and TCP setup with generation, without starting a sandbox."""

    with self._lock:
      if (
          not self._connected
          and self._connecting is None
          and self._bypass_sandbox is None
          and not _connect_suppressed()
      ):
        self._connecting = _submit(self._adapter.connect())

  def _try_connect(self) -> bool:
    """Connects once, or starts an uncached sandbox when the cache is down."""
    if self._bypass_sandbox is not None:
      return False
    if self._connected:
      return True
    if self._connecting is None and _connect_suppressed():
      self._stats.connect_skipped += 1
      self._enter_bypass(_run(self._start_fresh()))
      return False
    pending, self._connecting = self._connecting, None
    if pending is None:
      pending = _submit(self._adapter.connect())
    try:
      pending.result(timeout=float(self._config.connect_timeout_s) + 1.0)
    except Exception:  # pylint: disable=broad-exception-caught
      pending.cancel()
      self._connecting = pending  # Close the attempted client on episode exit.
      _note_connect_failure(self._config)
      self._enter_bypass(_run(self._start_fresh()))
      return False
    _note_connect_success()
    self._connected = True
    return True

  def _recover(self, current: Any, *, grading: bool) -> str:
    state = self._tracker.state
    if state is _CallState.COMPLETED and self._tracker.output is not None:
      self._stats.fallback_completed += 1
      sandbox, _applied = self._adapter.release_sandbox()
      self._enter_bypass(sandbox)
      return self._tracker.output
    if state is _CallState.NOT_STARTED:
      self._stats.fallback_not_started += 1
      try:
        sandbox = self.materialize()
      except Exception:
        self._stats.fallback_error += 1
        raise
      if grading:
        return _run(sandbox.execute(self._adapter.test_call()))
      return _run(sandbox.execute(current))
    self._stats.fallback_error += 1
    raise CacheUnavailable(
        f"TVCache failed while the current call was {state.value}"
    )

  def call(self, tool_call: Any) -> str:
    """Only mutations belong in future cache keys and sandbox replays."""
    result = self._execute(tool_call, grading=False)
    if self._bypass_sandbox is None and _call_mutates(tool_call):
      self._history.append(tool_call)
    return _tool_result(result)

  def call_many(self, calls: list[tool_cache.CachedToolCall]) -> list[str]:
    """Execute consecutive independent calls together, never across a write."""
    if self._config.snapshot or self._sandbox_cls is not InMemoryToolSandbox:
      return [self.call(call) for call in calls]
    results = []
    for independent, group in itertools.groupby(calls, _independent):
      batch = list(group)
      if not independent or len(batch) == 1:
        results.extend(self.call(call) for call in batch)
        continue
      connected = self._try_connect()
      values, healthy = _run(
          self._adapter.independent_reads(
              self._task_id, self._history, batch, connected=connected
          )
      )
      if connected and not healthy:
        self.materialize()  # Continue uncached without repeating completed reads.
      results.extend(map(_tool_result, values))
    return results

  def test(self) -> str:
    """Grades the episode without materializing a sandbox on a hit."""
    return self._execute(None, grading=True)

  def _execute(self, current: Any, *, grading: bool) -> str:
    if not self._try_connect():
      call = self._adapter.test_call() if grading else current
      return _run(self._bypass_sandbox.execute(call))
    self._tracker.begin(current, expect_test=grading)
    history = self._history if grading else [*self._history, current]
    try:
      return _run(self._adapter.execute(history, grading=grading))
    except CacheUnavailable:
      if self._config.snapshot:
        raise
      return self._recover(current, grading=grading)

  def materialize(self) -> Any:
    """Returns a sandbox with every mutating call applied.

    Enters bypass for the rest of this value-only episode.
    """
    if self._config.snapshot:
      raise RuntimeError("materialize() requires snapshot=false")
    if self._bypass_sandbox is not None:
      return self._bypass_sandbox
    sandbox: Any = None
    applied: list[str] = []
    if self._connected:
      sandbox, applied = self._adapter.release_sandbox()
    sandbox = _run(
        _WorkspaceRecovery.catch_up(
            sandbox,
            applied,
            self._history,
            self._sandbox_cls,
            self._task_id,
        )
    )
    self._enter_bypass(sandbox)
    return sandbox

  def close(self) -> None:
    """Stops the sandbox this bridge owns, then closes the executor."""
    with self._lock:
      pending, self._connecting = self._connecting, None
      if pending is not None:
        pending.cancel()
      close_client = self._connected or pending is not None

      async def _close() -> None:
        sandbox = self._bypass_sandbox
        self._bypass_sandbox = None
        if sandbox is not None:
          await _stop_sandbox(sandbox)
        if close_client:
          await self._adapter.close()

      try:
        if close_client or self._bypass_sandbox is not None:
          _run(_close())
      except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "TvcacheBridge.close failed for task %s", self._task_id
        )
      finally:
        self._connected = False
        self._bypass_sandbox = None
        self._history = []


def clear_in_memory_snapshots() -> None:
  """Clears the in-memory snapshot store (for tests)."""
  with _IN_MEMORY_LOCK:
    _IN_MEMORY_SNAPSHOTS.clear()
