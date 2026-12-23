# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import multiprocessing as mp
import queue
import threading
import time
from functools import partial

import pytest
import torch
from accelerate import PartialState
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.testing_utils import torch_device


pytest.importorskip("openenv.core.harness.training")
pytest.importorskip("aiohttp")

from openenv.core.harness import TrainingTrace, VerifyResult

from trl.experimental.async_distillation import AsyncDistillationConfig
from trl.experimental.async_distillation import openenv_harness

from ..testing_utils import TrlTestCase, is_ampere_or_newer


TEACHER_TOP_K = 4


def entry(node_id, prompt, completion, mask=None):
    return {
        "prompt_token_ids": prompt,
        "completion_token_ids": completion,
        "per_token_logps": [-0.1] * len(completion),
        "loss_mask": mask if mask is not None else [0] * len(prompt) + [1] * len(completion),
        "request": {"messages": [{"role": "user", "content": "task"}]},
        "response": {"choices": [{"message": {"role": "assistant", "content": "answer"}}]},
        "metadata": {"node_id": node_id},
    }


# The second turn extends the first: its prompt is the first turn's prompt and completion, then a tool result (5)
EXTENDING_TURNS = [entry("0", [1, 2], [3, 4], [0, 0, 1, 0]), entry("1", [1, 2, 3, 4, 5], [6, 7])]
# The second turn rewrites the history (context compaction), so it starts a new sequence
REWRITTEN_TURNS = [entry("0", [1, 2], [3, 4]), entry("1", [1, 9, 5], [6])]


class Session:
    """Stand-in for a remote Harbor session that replays a captured trace."""

    def __init__(self, entries, env_reward=1.0):
        self.entries = entries
        self.env_reward = env_reward
        self.closed = threading.Event()

    def initial_messages(self):
        return []

    def list_tools(self):
        return []

    def call_tool(self, *args, **kwargs):
        raise NotImplementedError

    def wait_for_completion(self, timeout_s=None):
        return 0

    def fetch_training_trace(self):
        return TrainingTrace.from_entries(self.entries)

    def verify(self, transcript):
        return VerifyResult(env_reward=self.env_reward)

    def close(self):
        self.closed.set()


class SessionFactory:
    """Picklable stand-in for a Harbor factory: every session replays `entries`."""

    def __init__(self, entries, sampling=None):
        self.entries = entries
        self.sampling = sampling
        self.prompts = []

    def create(self, prompt, **kwargs):
        if self.entries is None:
            raise ConnectionError("harness server unreachable")
        self.prompts.append(prompt)
        return Session(self.entries)


@pytest.fixture
def teacher_server():
    """A vLLM teacher that scores every position with the same single candidate, token 7."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    requests = []

    async def completions(request):
        payload = await request.json()
        requests.append(payload)
        position = {"7": {"logprob": -0.5, "rank": 1}}
        return web.json_response({"choices": [{"prompt_logprobs": [position] * len(payload["prompt"])}]})

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    server = TestServer(app)
    server.requests = requests
    return server


def make_loop(harness_session_factory, teacher_server_urls, **kwargs):
    PartialState()
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
    loop = openenv_harness._HarnessRolloutLoop(
        harness_session_factory=harness_session_factory,
        model_name="test",
        dataset=[{"prompt": [{"role": "user", "content": "task"}], "environment": "data", "teacher_id": "data"}],
        processing_class=tokenizer,
        eos_token_ids=[tokenizer.eos_token_id],
        rollout_buffer=queue.Queue(),
        model_version_value=mp.Value("i", 0),
        token_allowance=mp.Value("q", 10**12),
        heartbeat_value=mp.Value("d", 0.0),
        failed_event=threading.Event(),
        exception_info_queue=queue.Queue(),
        metrics_queue=queue.Queue(),
        max_concurrent_rollouts=2,
        teacher_server_urls=teacher_server_urls,
        teacher_top_k=TEACHER_TOP_K,
        vllm_server_timeout=30,
        **kwargs,
    )
    # Normally resolved from each teacher server's /v1/models in `_run_loops`
    loop.teacher_model_names = {teacher_id: f"{teacher_id}-model" for teacher_id in teacher_server_urls}
    loop.teacher_max_model_lens = dict.fromkeys(teacher_server_urls, 1000)
    return loop


def generate(loop, teacher_server, row):
    """Run the loop's `_generate_and_score` on one row against `teacher_server`, and return its samples."""

    async def run():
        async with teacher_server as server:
            import aiohttp

            url = str(server.make_url("")).rstrip("/")
            loop.teacher_server_urls = dict.fromkeys(loop.teacher_server_urls, url)
            async with aiohttp.ClientSession() as session:
                loop.session = session
                return await loop._generate_and_score(0, row)

    try:
        return loop._loop.run_until_complete(run())
    finally:
        loop._session_pool.shutdown(wait=True)
        loop._loop.close()


ROW = {"prompt": [{"role": "user", "content": "task"}], "environment": "data", "teacher_id": "data"}


def test_extending_turns_are_scored_once_as_one_sequence():
    chains = openenv_harness._chains_from_training_trace(TrainingTrace.from_entries(EXTENDING_TURNS))
    # The tool result (5) and the first turn's untrained token (4) stay context; both completions keep their positions
    assert chains == [([1, 2, 3, 4, 5, 6, 7], [0, 0, 1, 0, 0, 1, 1])]


def test_rewritten_history_starts_a_new_sequence():
    chains = openenv_harness._chains_from_training_trace(TrainingTrace.from_entries(REWRITTEN_TURNS))
    assert chains == [([1, 2, 3, 4], [0, 0, 1, 1]), ([1, 9, 5, 6], [0, 0, 0, 1])]


def test_session_becomes_one_sample_with_the_capture_mask(teacher_server):
    loop = make_loop(partial(SessionFactory, EXTENDING_TURNS), {"data": "http://unused"})
    (sample,) = generate(loop, teacher_server, ROW)
    assert sample.input_ids.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert sample.completion_mask.tolist() == [0, 0, 1, 0, 0, 1, 1]
    assert sample.teacher_id == "data"
    # One teacher call for the whole sequence, which scores from the first trained position on
    (payload,) = teacher_server.requests
    assert payload["prompt"] == [1, 2, 3, 4, 5, 6, 7] and payload["model"] == "data-model"
    assert (sample.teacher_topk_ids[:2] == -1).all()
    assert (sample.teacher_topk_ids[2:, 0] == 7).all()


def test_rewritten_history_gives_one_sample_per_sequence(teacher_server):
    loop = make_loop(partial(SessionFactory, REWRITTEN_TURNS), {"data": "http://unused"})
    samples = generate(loop, teacher_server, ROW)
    assert [sample.input_ids.tolist() for sample in samples] == [[1, 2, 3, 4], [1, 9, 5, 6]]
    assert len(teacher_server.requests) == 2


def test_each_environment_uses_its_own_factory(teacher_server):
    factories = {"data": partial(SessionFactory, EXTENDING_TURNS), "code": partial(SessionFactory, REWRITTEN_TURNS)}
    loop = make_loop(factories, {"data": "http://unused", "code": "http://unused"})
    samples = generate(loop, teacher_server, {**ROW, "environment": "code", "teacher_id": "code"})
    assert [sample.teacher_id for sample in samples] == ["code", "code"]
    assert loop._factories["code"].prompts == [ROW["prompt"]] and loop._factories["data"].prompts == []


def test_failed_session_gives_no_sample_and_persistent_failures_stop_the_worker(teacher_server):
    loop = make_loop(
        partial(SessionFactory, None),
        {"data": "http://unused"},
        max_session_failures_per_slot=1,
        max_session_backoff_s=0,
    )

    async def run():
        assert await loop._generate_and_score(0, ROW) == []
        # 1 failure per slot x 2 slots
        with pytest.raises(RuntimeError, match="2 harness sessions in a row"):
            await loop._generate_and_score(1, ROW)

    try:
        loop._loop.run_until_complete(run())
    finally:
        loop._session_pool.shutdown(wait=True)
        loop._loop.close()


def test_session_failing_after_stop_is_dropped_without_a_warning(caplog):
    loop = make_loop(partial(SessionFactory, EXTENDING_TURNS), {"data": "http://unused"})
    session = Session(EXTENDING_TURNS)

    def stop_while_the_agent_runs(timeout_s=None):
        loop._stop_event.set()
        return 0

    def capture_lost_on_close():
        raise RuntimeError("rollout produced no capture")

    session.wait_for_completion = stop_while_the_agent_runs
    session.fetch_training_trace = capture_lost_on_close
    loop._factories[None].create = lambda prompt, **kwargs: session
    try:
        with caplog.at_level("WARNING"):
            assert loop._run_session(ROW, 0) is None
        assert "harness rollout failed" not in caplog.text
        assert session.closed.is_set()
    finally:
        loop._session_pool.shutdown(wait=True)
        loop._loop.close()


def test_worker_queues_every_sample_of_a_rollout(teacher_server):
    loop = make_loop(partial(SessionFactory, REWRITTEN_TURNS), {"data": "http://unused"})

    async def run():
        async with teacher_server as server:
            url = str(server.make_url("")).rstrip("/")
            loop.teacher_server_urls = {"data": url}
            loop._resolve_teacher_model_names = partial(asyncio.sleep, 0)  # names are set by `make_loop`
            runner = asyncio.create_task(loop._run_loops(loop._stop_event))
            deadline = time.monotonic() + 10
            while loop.rollout_buffer.qsize() < 4:
                if runner.done():
                    await runner
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            loop._stop_event.set()
            await asyncio.wait_for(runner, timeout=10)

    try:
        loop._loop.run_until_complete(run())
    finally:
        loop._loop.close()
    samples = [loop.rollout_buffer.get_nowait() for _ in range(4)]
    # Both sequences of a rollout reach the queue, under that rollout's prompt id
    assert [sample.input_ids.tolist() for sample in samples[:2]] == [[1, 2, 3, 4], [1, 9, 5, 6]]
    assert samples[0].prompt_id == samples[1].prompt_id


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="Flash Attention requires Ampere or newer GPU, XPU, or ROCm",
)
class TestHarnessAsyncDistillationTrainer(TrlTestCase):
    def test_init_runs_the_harness_loop_in_the_rollout_worker(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        factory = partial(SessionFactory, EXTENDING_TURNS)
        trainer = openenv_harness.HarnessAsyncDistillationTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            harness_session_factory=factory,
            train_dataset=dataset,
            args=AsyncDistillationConfig(output_dir=self.tmp_dir, report_to="none"),
        )
        assert trainer.rollout_worker._loop_cls is openenv_harness._HarnessRolloutLoop
        assert trainer.rollout_worker._loop_kwargs["harness_session_factory"] is factory
