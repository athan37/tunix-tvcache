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

"""Software Engineering Environment (SWEEnv) for code-related tasks."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional, cast

import numpy as np
from examples.deepswe import sandbox_utils
from tunix.rl.agentic.environments.base_environment import BaseTaskEnv
from tunix.rl.agentic.environments.base_environment import EnvStepResult
from tunix.rl.agentic.tools import tool_cache

# Re-exports for backward compatibility
PrewarmDatasetIterator = sandbox_utils.PrewarmDatasetIterator
_init_global_fleet = sandbox_utils.init_global_fleet
_get_global_fleet = sandbox_utils.get_global_fleet
_teardown_global_fleet = sandbox_utils.teardown_global_fleet
_patch_r2egym_for_agent_sandbox = sandbox_utils.patch_r2egym_for_agent_sandbox
_normalize_tasks_for_fleet = sandbox_utils.normalize_tasks_for_fleet
_get_image_rewrite_fn = sandbox_utils.get_image_rewrite_fn
_MAX_IN_FLIGHT_BATCHES = 2
_GLOBAL_FLEET = None


# pylint: disable=g-import-not-at-top,g-blanket-type-suppression,g-multiple-import
try:
  import r2egym
  from r2egym.agenthub.action import Action
  from r2egym.agenthub.environment.env import EnvArgs, RepoEnv
except ImportError:
  r2egym = cast(Any, None)
  EnvArgs = cast(Any, None)
  RepoEnv = cast(Any, None)
  Action = cast(Any, None)
# pylint: enable=g-import-not-at-top,g-blanket-type-suppression,g-multiple-import

if r2egym:
  R2EGYM_PATH = os.path.dirname(r2egym.__file__)
else:
  R2EGYM_PATH = ""
# List of tools to be used in the environment.
R2EGYM_COMMAND_FILES = [
    os.path.join(R2EGYM_PATH, "agenthub/tools/r2egym/file_editor.py"),
    os.path.join(R2EGYM_PATH, "agenthub/tools/search.py"),
    os.path.join(R2EGYM_PATH, "agenthub/tools/r2egym/execute_bash.py"),
    os.path.join(R2EGYM_PATH, "agenthub/tools/finish.py"),
]

SWEAGENT_COMMAND_FILES = [
    os.path.join(R2EGYM_PATH, "agenthub/tools/str_replace_editor.py"),
    os.path.join(R2EGYM_PATH, "agenthub/tools/execute_bash.py"),
    os.path.join(R2EGYM_PATH, "agenthub/tools/submit.py"),
]


def _unpack_entry(entry: dict) -> dict:
  """Utility to clean up and unpack the dataset entry."""
  unpacked_entry = {}
  for k, v in entry.items():
    if isinstance(v, np.ndarray):
      unpacked_entry[k] = v.item()
    elif isinstance(v, list):
      if len(v) != 1:
        raise ValueError(
            f"Can only convert a list of size 1; got size {len(v)}"
        )
      unpacked_entry[k] = v[0]
    else:
      unpacked_entry[k] = v
  return unpacked_entry


class SWEEnv(tool_cache.CachedEnvironment, BaseTaskEnv):
  """Software Engineering Environment for code-related tasks."""

  def __init__(
      self,
      entry: dict,
      group_id: int | None = None,
      pair_index: int | None = None,
      step_timeout: int = 30 * 60,
      reward_timeout: int = 30 * 60,
      backend: str = "kubernetes",
      delete_image: bool = False,
      verbose: bool = False,
      scaffold: str = "r2egym",
      max_steps: int = 1,
      use_agent_sandbox: bool = False,
      fleet: Any | None = None,
      tvcache: Any | None = None,
  ):
    """Initialize the SWE environment.

    Args:
        entry: Dataset containing the tasks. If None, uses default dataset.
        group_id: ID of the group to which the task belongs.
        pair_index: Index of the pair to use. If None, selects a random pair.
        step_timeout: Timeout for each step in seconds.
        reward_timeout: Timeout for reward computation in seconds.
        backend: Backend to use for the environment.
        delete_image: Whether to delete the Docker image after closing.
        verbose: Verbose output toggle.
        scaffold: Scaffold tool set ('r2egym' or 'sweagent').
        max_steps: Maximum interaction steps.
        use_agent_sandbox: If True, strictly forces SandboxFleet and
          AgentSandboxRuntime.
        fleet: Optional SandboxFleet instance to use.
        tvcache: Optional grading cache factory or TVCache settings mapping.
          When set, tool steps and final grading go through tvclient.
    """
    self.entry = _unpack_entry(entry)
    self.step_timeout = step_timeout
    self.reward_timeout = reward_timeout
    self.total_steps = 0
    self.delete_image = delete_image
    self.backend = backend
    self.env: Any = None
    self.handle: Any = None
    self.verbose = verbose
    self.scaffold = scaffold
    self.use_agent_sandbox = use_agent_sandbox
    self.fleet = fleet
    self._init_tool_cache(tvcache)

    assert scaffold in [
        "r2egym",
        "sweagent",
    ], f"Invalid scaffold: {scaffold}, must be one of ['r2egym', 'sweagent']"
    super().__init__(max_steps=max_steps)

    if not hasattr(self, "extra_kwargs"):
      self.extra_kwargs = {}

    self.extra_kwargs["group_id"] = group_id
    self.extra_kwargs["pair_index"] = pair_index

  def _init_agent_sandbox_env(self) -> None:
    sandbox_utils.patch_r2egym_for_agent_sandbox()
    from agent_sandbox_rl import Task  # pyrefly: ignore[missing-import]
    from agent_sandbox_rl.adapters.r2egym import (  # pyrefly: ignore[missing-import]
        make_fleet_repo_env,
        r2egym_command_files,
    )

    fleet = self.fleet or sandbox_utils.get_global_fleet()
    msg = "[SWEEnv] Acquiring SandboxHandle from SandboxFleet!"
    logging.info(msg)
    task_id = str(
        self.entry.get("instance_id", self.entry.get("docker_image", "default"))
    )
    task_img = self.entry.get("docker_image", "default")
    if isinstance(task_img, (list, np.ndarray)):
      task_img = task_img[0] if len(task_img) > 0 else "default"
    task_img_str = str(task_img)
    rewrite_fn = _get_image_rewrite_fn(
        getattr(fleet, "_image_rewrite_fn", None)
    )
    if rewrite_fn:
      task_img_str = rewrite_fn(task_img_str)
    task = Task(
        id=task_id,
        image=task_img_str,
        metadata={"ds": self.entry},
    )
    sandbox_utils.ensure_tasks_in_fleet_plan(
        fleet, [task], scaffold=self.scaffold
    )
    max_acquire_retries = 5
    for attempt in range(max_acquire_retries):
      try:
        self.handle = fleet.acquire(task)
        break
      except Exception as e:
        if attempt < max_acquire_retries - 1:
          logging.warning(
              "[SWEEnv] fleet.acquire failed (attempt %d/%d): %s; retrying in"
              " %ds...",
              attempt + 1,
              max_acquire_retries,
              e,
              5 * (attempt + 1),
          )
          time.sleep(5 * (attempt + 1))
        else:
          raise
    try:
      cmd_files = r2egym_command_files()
    except Exception:  # pylint: disable=broad-exception-caught
      cmd_files = None
    self.env = make_fleet_repo_env(
        self.handle,
        command_files=cmd_files,
        step_timeout=self.step_timeout,
        reward_timeout=self.reward_timeout,
        verbose=self.verbose,
    )

  def _init_local_repo_env(self) -> None:
    # Initialize standard local Docker RepoEnv
    global EnvArgs, RepoEnv, Action
    if EnvArgs is None:
      from r2egym.agenthub.action import Action
      from r2egym.agenthub.environment.env import EnvArgs, RepoEnv
    env_args = EnvArgs(ds=self.entry)
    self.env = RepoEnv(
        env_args,
        backend=self.backend,
        step_timeout=self.step_timeout,
        reward_timeout=self.reward_timeout,
        verbose=self.verbose,
    )
    if self.scaffold == "r2egym":
      self.env.add_commands(R2EGYM_COMMAND_FILES)
    elif self.scaffold == "sweagent":
      self.env.add_commands(SWEAGENT_COMMAND_FILES)

  @classmethod
  def local_fork_bank(
      cls, config, entries, *, roots_per_task=1, hot_copies=1, **env_kwargs
  ):
    """Builds a worker-local bank with a separate RepoEnv owner for each copy.

    Use the same environment options for warm-up and for the rollout. A batch
    may repeat an instance, but it only needs one registration per cache key.
    """
    from examples.deepswe import r2egym_tvcache  # pylint: disable=g-import-not-at-top
    from tunix.rl.agentic.tools import tvcache  # pylint: disable=g-import-not-at-top
    from tunix.rl.agentic.tools import tvcache_fork_bank  # pylint: disable=g-import-not-at-top

    if env_kwargs.get("backend") not in ("docker", "docker-readwrite") or (
        env_kwargs.get("use_agent_sandbox")
    ):
      raise ValueError("A local fork bank requires a Docker backend")

    def factory(entry):
      def create(task_name, env_id=None):
        owner = cls(entry=dict(entry), **env_kwargs)
        return r2egym_tvcache.bind_sandbox_cls(owner)(task_name, env_id)

      return create

    factories = {}
    for entry in entries:
      env = cls(entry=entry, **env_kwargs)
      key = tvcache.cache_task_id(
          config.namespace,
          env.entry,
          env._tvcache_identity_extra(),
          task_id_key=config.task_id_key or "instance_id",
      )
      factories[key] = factory(env.entry)
    return tvcache_fork_bank.TvcacheForkBank(
        config, factories, roots_per_task=roots_per_task, hot_copies=hot_copies
    )

  def _task_instruction_from_entry(self) -> str:
    """Returns the problem text without needing a running container."""
    for key in ("problem_statement", "instruction", "prompt"):
      value = self.entry.get(key)
      if value:
        return str(value)
    return str(self.entry.get("instance_id", ""))

  def _reset_tvcache_episode(self) -> None:
    from examples.deepswe import r2egym_tvcache  # pylint: disable=g-import-not-at-top

    self._drop_tvcache_bridge()
    assert self._tvcache_config is not None
    self._tvcache_bridge = self._tvcache_config.open_episode(
        self.entry,
        extra=self._tvcache_identity_extra(),
        default_key="instance_id",
        sandbox_cls=r2egym_tvcache.bind_sandbox_cls(self),
    )

  def _resolved_sandbox_image(self) -> str:
    """Returns the image the sandbox would start, after rewrite."""
    task_img = self.entry.get("docker_image", "")
    if isinstance(task_img, (list, np.ndarray)):
      task_img = task_img[0] if len(task_img) > 0 else ""
    task_img_str = str(task_img)
    fleet = self.fleet or getattr(sandbox_utils, "_GLOBAL_FLEET", None)
    rewrite_fn = _get_image_rewrite_fn(
        getattr(fleet, "_image_rewrite_fn", None) if fleet is not None else None
    )
    if rewrite_fn and task_img_str:
      task_img_str = rewrite_fn(task_img_str)
    return task_img_str

  def _tvcache_identity_extra(self) -> dict[str, Any]:
    """Image and grading settings that must not share a cache entry."""
    return {
        "image": self._resolved_sandbox_image(),
        "grading": {
            "scaffold": self.scaffold,
            "step_timeout": self.step_timeout,
            "reward_timeout": self.reward_timeout,
            "backend": self.backend,
        },
    }

  def _final_reward_via_tvcache(self) -> float:
    assert self._tvcache_bridge is not None
    return float(cast(tool_cache.GradingCache, self._tvcache_bridge).test())

  def _initial_observation(self) -> Any:
    self.total_steps = 0
    if self._tvcache_config is not None:
      # Executor owns container lifecycle; do not start one here.
      if self.env is not None:
        try:
          self.env.close()
        except Exception:  # pylint: disable=broad-exception-caught
          logging.exception(
              "[SWEEnv] Failed to close leftover env before TVCache"
          )
        self.env = None
      self._reset_tvcache_episode()
      self.final_reward_fn = self._final_reward_via_tvcache
      return self._task_instruction_from_entry()

    if not self.env:
      if self.use_agent_sandbox:
        self._init_agent_sandbox_env()
      else:
        self._init_local_repo_env()
    else:
      self.env.reset()

    self.final_reward_fn = (
        self.env.compute_reward
    )  # pyrefly: ignore[missing-attribute]

    # Polls docker runtime to get task instruction.
    return self.env.get_task_instruction()  # pyrefly: ignore[missing-attribute]

  def _step_impl(self, action: Any) -> EnvStepResult:
    global Action
    if isinstance(action, str):
      if Action is None:
        from r2egym.agenthub.action import Action
      action_obj = Action.from_string(action)
    else:
      action_obj = action

    if not action_obj.function_name:
      return EnvStepResult(
          observation="",
          reward=0,
          done=False,
          info={"max_steps": self.max_steps},
      )

    if self._tvcache_bridge is not None:
      from examples.deepswe import r2egym_tvcache  # pylint: disable=g-import-not-at-top

      raw = self._tvcache_bridge.call(
          r2egym_tvcache.make_r2egym_tool_call(action_obj)
      )
      self.total_steps += 1
      if raw.startswith("Failed to execute:"):
        return EnvStepResult(
            observation=raw,
            reward=0,
            done=False,
            info={"max_steps": self.max_steps, "error": raw},
        )
      payload = json.loads(raw)
      return EnvStepResult(
          observation=str(payload.get("obs", "")),
          reward=payload.get("reward", 0),
          done=bool(payload.get("done", False)),
          info=payload.get("info", {}),
      )

    # RepoEnv always returns 0 reward, must be evaluated by DockerRuntime.
    if not self.env:
      raise ValueError("Environment not initialized")
    obs, reward, done, info = self.env.step(action_obj)

    self.total_steps += 1

    return EnvStepResult(
        observation=str(obs), reward=reward, done=done, info=info
    )

  def close(self) -> None:
    """Close the environment and clean up resources."""
    self._drop_tvcache_bridge()

    env = self.env
    if env is not None:
      env.close()
      self.env = None

    fleet = self.fleet or getattr(sandbox_utils, "_GLOBAL_FLEET", None)
    if (
        hasattr(self, "handle")
        and self.handle is not None
        and fleet is not None
    ):
      msg = "[SWEEnv] Releasing SandboxHandle back to SandboxFleet."
      logging.info(msg)
      fleet.release(self.handle)
      self.handle = None

    if (
        self.delete_image
        and not self.use_agent_sandbox
        and env is not None
        and hasattr(env, "runtime")
    ):
      docker_image = getattr(env.runtime, "docker_image", None)
      if docker_image:
        os.system(f"docker rmi {docker_image}")

  @staticmethod
  def from_dict(
      extra_info: dict | str,
  ) -> "SWEEnv":  # pyrefly: ignore[bad-override]
    """Create an environment instance from JSON configuration.

    Args:
        extra_info: Dictionary containing configuration parameters. The entire
          dict will be used as 'entry', and any keys matching __init__
          parameters will be extracted and passed.

    Returns:
        Initialized SWEEnv instance
    """
    import inspect

    if isinstance(extra_info, str):
      extra_info = json.loads(extra_info)

    sig = inspect.signature(SWEEnv.__init__)
    init_params = {}
    for param_name, param in sig.parameters.items():
      if param_name == "self":
        continue
      if param_name in extra_info:
        init_params[param_name] = extra_info[param_name]
      # else if param has default value, use the default value
    init_params["entry"] = extra_info
    return SWEEnv(**init_params)
