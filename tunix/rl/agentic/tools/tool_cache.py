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

"""Tool cache contracts and episode ownership shared by agent environments."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
from typing import Any, Protocol, runtime_checkable

from tunix.rl.agentic.tools import base_tool


@dataclasses.dataclass(frozen=True)
class CachedToolCall:
  """The payload is local to the sandbox and never part of the cache key."""

  name: str
  arguments: dict[str, Any]
  mutates: bool
  payload: Any = None

  def to_dict(self) -> dict[str, Any]:
    return {"name": self.name, "arguments": self.arguments}

  def serialize(self) -> str:
    return json.dumps(self.to_dict(), sort_keys=True)

  def will_mutate_state(self) -> bool:
    return self.mutates


def make_cached_tool_call(
    name: str,
    arguments: Mapping[str, Any],
    *,
    mutates: bool,
    payload: Any = None,
) -> CachedToolCall:
  return CachedToolCall(name, dict(arguments), bool(mutates), payload)


def make_tool_call(
    tool: base_tool.BaseTool, call: base_tool.ToolCall
) -> CachedToolCall:
  return make_cached_tool_call(
      call.name,
      call.arguments,
      mutates=tool.will_mutate_state(**call.arguments),
      payload=tool,
  )


class ToolCache(Protocol):
  """One episode, with calls in model order and independent sandbox state."""

  def call(self, tool_call: CachedToolCall) -> str:
    ...

  def stats(self) -> dict[str, int]:
    ...

  def close(self) -> None:
    ...


@runtime_checkable
class BatchCache(ToolCache, Protocol):
  """Optional ordered batch operation. The backend owns concurrency safety."""

  def call_many(self, calls: list[CachedToolCall]) -> list[str]:
    ...


class GradingCache(ToolCache, Protocol):
  """Additional operation required by environments with terminal grading."""

  def test(self) -> str:
    ...


class CacheFactory(Protocol):
  """Creates a fresh cache session on every environment reset."""

  def open_episode(
      self,
      task: Mapping[str, Any],
      *,
      extra: Mapping[str, Any] | None = None,
      default_key: str | None = None,
      sandbox_cls: type | None = None,
  ) -> ToolCache:
    ...


class CachedEnvironment:
  """Shared lifecycle for environments accepting a factory or legacy mapping."""

  _tvcache_config: CacheFactory | None
  _tvcache_bridge: ToolCache | None = None
  _tvcache_stats: dict[str, int] | None = None

  def _init_tool_cache(self, config: Any) -> None:
    if config is None or callable(getattr(config, "open_episode", None)):
      self._tvcache_config = config
    elif isinstance(config, Mapping) or hasattr(config, "keys"):
      from tunix.rl.agentic.tools import tvcache  # pylint: disable=g-import-not-at-top

      self._tvcache_config = tvcache.TvcacheConfig(**dict(config))
    else:
      raise TypeError("tvcache must be a cache factory, mapping, or None")

  def _drop_tvcache_bridge(self) -> None:
    bridge = self._tvcache_bridge
    if bridge is not None:
      self._tvcache_bridge = None
      try:
        self._tvcache_stats = bridge.stats()
      finally:
        bridge.close()

  def tool_cache_stats(self) -> dict[str, int] | None:
    """Trajectory collection reads counters even after the episode closes."""
    if self._tvcache_bridge is not None:
      return self._tvcache_bridge.stats()
    return self._tvcache_stats
