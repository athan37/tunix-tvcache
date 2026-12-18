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


"""Regression tests for opt-in tool caching across rollouts."""

import contextlib
import os
import uuid

from absl.testing import absltest
from tunix.rl.agentic.tools import base_tool
from tunix.rl.agentic.tools import calculator_tool
from tunix.rl.agentic.tools import tvcache


class ToolCacheTest(absltest.TestCase):

  def test_cache_identity_includes_run_and_sandbox(self):
    task = {"instance_id": "repair"}
    key = tvcache.cache_task_id("run", task, {"image": "a"})
    self.assertNotEqual(
        key, tvcache.cache_task_id("other", task, {"image": "a"})
    )
    self.assertNotEqual(key, tvcache.cache_task_id("run", task, {"image": "b"}))

  @absltest.skipUnless(
      os.getenv("TVCACHE_TEST_ADDR"), "Requires a TVCache server"
  )
  def test_second_rollout_reuses_result_only_for_same_task(self):
    host, port = os.environ["TVCACHE_TEST_ADDR"].rsplit(":", 1)
    config = tvcache.TvcacheConfig(
        host=host, port=int(port), namespace=uuid.uuid4().hex
    )
    tool = calculator_tool.CalculatorTool(name="calc", description="add")
    call = tvcache.make_tool_call(
        tool,
        base_tool.ToolCall(name="calc", arguments={"a": 2, "b": 3, "op": "+"}),
    )
    for task, hits in (("a", 0), ("a", 1), ("b", 0)):
      with contextlib.closing(config.open_episode({"id": task})) as episode:
        self.assertIn("5", episode.call(call))
        self.assertEqual(episode.stats()["hits"], hits)
        self.assertEqual(episode.stats()["misses"], 1 - hits)


if __name__ == "__main__":
  absltest.main()
