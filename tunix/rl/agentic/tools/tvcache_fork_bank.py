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

"""Worker-local TVCache fork bank for a fixed batch of task identities."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from concurrent import futures
import contextlib
import threading
from typing import Any
import uuid

from tunix.rl.agentic.tools import tvcache


class _ScopedClient:
  """Limit the global hot list to sandboxes this worker can restore."""

  def __init__(self, client, tasks, admit=None):
    self._admit = admit
    self._client = client
    self._tasks = tasks

  def __getattr__(self, name):
    return getattr(self._client, name)

  async def list_hot_sandboxes(self, limit):
    if not self._tasks or not limit:
      return []
    candidates = await self._client.list_hot_sandboxes(limit)
    return [
        item
        for item in candidates
        if item.task_id in self._tasks
        and (self._admit is None or self._admit(item.sandbox_id))
    ]


class TvcacheForkBank:
  """Cache factory owning unused live sandboxes between rollout groups.

  Pass factories keyed by cache_task_id. Each factory must construct a fresh,
  independently owned sandbox given task_name and env_id. Call warm_up before
  each group. Close all episodes before closing the bank. An optional
  admit_snapshot predicate filters speculative copies only. On-demand
  restores remain available for every snapshot.
  """

  def __init__(
      self,
      config: tvcache.TvcacheConfig,
      factories: Mapping[str, Callable[..., Any]],
      *,
      roots_per_task: int = 1,
      hot_copies: int = 1,
      admit_snapshot: Callable[[str], bool] | None = None,
  ):
    if roots_per_task < 0 or hot_copies < 0:
      raise ValueError("Fork counts must be nonnegative")
    self._config = config
    self._factories = dict(factories)
    self._ready: dict[tuple[str, str], Any] = {}
    self._lock = threading.Lock()
    self._closed = False
    self._bank = tvcache._require_tvclient().ForkBank(
        self._sandbox_type(preparing=True),
        list(self._factories),
        warm_roots_per_task=roots_per_task,
        copies_per_node=hot_copies,
        host=config.host,
        port=config.port,
    )
    self._bank.client.timeout = config.rpc_timeout_s
    self._bank.client.retries = 0
    self._bank.client = _ScopedClient(
        self._bank.client,
        self._factories.keys() if config.snapshot and hot_copies else (),
        admit_snapshot,
    )

  def _sandbox_type(self, *, preparing: bool, fallback: type | None = None):
    """Adapt live-ID checkout to Python sandboxes that only restore snapshots."""
    bank = self

    class Sandbox:

      def __init__(self, task_name: str, env_id: str | None = None):
        self.task_name = task_name
        self.ticket = None
        self.inner = (
            bank._ready.pop((task_name, env_id), None) if env_id else None
        )
        if self.inner is None:
          factory = fallback or bank._factories[task_name]
          self.inner = factory(task_name=task_name, env_id=env_id)

      async def start(self):
        try:
          await self.inner.start()
        except BaseException:
          await tvcache._stop_sandbox(self.inner)
          raise
        if preparing:
          self.ticket = uuid.uuid4().hex
          bank._ready[self.task_name, self.ticket] = self.inner

      def get_id(self):
        return self.ticket or self.inner.get_id()

      async def execute(self, call):
        return await self.inner.execute(call)

      async def fork(self):
        return await self.inner.fork()

      async def stop(self):
        await self.inner.stop()

    return Sandbox

  def warm_up(self, *, top_k: int = 10) -> None:
    """Refill roots and restore hot copies before starting the next batch."""
    if top_k < 0:
      raise ValueError("top_k must be nonnegative")
    with self._lock:
      if self._closed:
        raise RuntimeError("Fork bank is closed")
      try:
        tvcache._run(self._bank.warm_up(top_k=top_k))
      except BaseException:
        self._shutdown()
        raise

  @contextlib.contextmanager
  def prepare_during(
      self, *, top_k: int = 10
  ) -> Iterator[futures.Future[None]]:
    """Refill while the caller runs independent inference or training.

    Enter after closing the previous batch. Open new episodes after exiting.
    The dedicated thread keeps the TVCache event loop and its workers free.
    """
    with futures.ThreadPoolExecutor(max_workers=1) as worker:
      ready = worker.submit(self.warm_up, top_k=top_k)
      yield ready
      ready.result()

  def open_episode(
      self,
      task: Mapping[str, Any],
      *,
      extra: Mapping[str, Any] | None = None,
      default_key: str | None = None,
      sandbox_cls: type | None = None,
  ) -> tvcache.TvcacheBridge:
    key = tvcache.cache_task_id(
        self._config.namespace,
        task,
        extra,
        task_id_key=self._config.task_id_key or default_key,
    )
    with self._lock:
      if self._closed:
        raise RuntimeError("Fork bank is closed")
      if key not in self._factories:
        raise KeyError(f"Unregistered fork bank task: {key}")
      bridge = tvcache.TvcacheBridge(
          self._config,
          key,
          sandbox_cls=self._sandbox_type(preparing=False, fallback=sandbox_cls),
          fork_bank=self._bank,
      )
      bridge.preconnect()
      return bridge

  def _shutdown(self):
    async def shutdown():
      try:
        await self._bank.stop()
      finally:
        # A failed fork-cost report can leave a copy outside the shelf.
        while self._ready:
          _, sandbox = self._ready.popitem()
          await tvcache._stop_sandbox(sandbox)

    self._closed = True
    tvcache._run(shutdown())

  def close(self) -> None:
    with self._lock:
      if not self._closed:
        self._shutdown()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()
