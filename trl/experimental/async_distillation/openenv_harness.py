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

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
from accelerate.logging import get_logger
from datasets import Dataset, IterableDataset
from openenv.core.harness import ResourceSessionFactory, TraceEntry, TrainableSession, TrainingTrace
from openenv.core.harness.capture.upstream import training_sampling
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback

from .async_distillation_config import AsyncDistillationConfig
from .async_distillation_trainer import AsyncDistillationTrainer
from .async_rollout_worker import RolloutSample, _AsyncRolloutLoop


if TYPE_CHECKING:
    from peft import PeftConfig


logger = get_logger(__name__)

Message = dict[str, Any]


class CaptureContractError(ValueError):
    """Captured tokens or masks do not satisfy the training contract."""


def _chains_from_training_trace(trace: TrainingTrace) -> list[tuple[list[int], list[int]]]:
    """Group the captured turns into the sequences the teacher scores, one call each.

    An agent that keeps its whole history sends, as each turn's prompt, the previous turn's prompt and completion
    followed by the tool results. Such a turn extends the previous sequence: earlier completions keep their positions
    and loss mask, and the appended context is masked out. A turn whose prompt rewrites the history (for example
    context compaction) starts a new sequence. Returns `(input_ids, loss_mask)` pairs, the mask covering the whole
    sequence.
    """
    chains: list[tuple[list[int], list[int]]] = []
    for turn in trace.turns:
        input_ids = [*turn.prompt_token_ids, *turn.completion_token_ids]
        if chains:
            previous_ids, previous_mask = chains[-1]
            if len(turn.prompt_token_ids) >= len(previous_ids) and input_ids[: len(previous_ids)] == previous_ids:
                # Prompt positions of a captured turn are masked out, so the new positions keep the turn's own mask
                chains[-1] = (input_ids, previous_mask + turn.loss_mask[len(previous_ids) :])
                continue
        chains.append((input_ids, list(turn.loss_mask)))
    return chains


def _messages_from_trace(entries: list[TraceEntry]) -> list[Message]:
    """Return the last selected request's messages followed by its assistant reply."""
    if not entries:
        return []
    last = entries[-1]
    choices = (last.get("response") or {}).get("choices") or []
    content = choices[0]["message"].get("content", "") if choices else ""
    return list(last["request"].get("messages") or []) + [{"role": "assistant", "content": content}]


class _HarnessRolloutLoop(_AsyncRolloutLoop):
    """`_AsyncRolloutLoop` whose rollouts are OpenEnv harness sessions instead of a single sampled turn.

    The agent owns its loop and samples from the student's vLLM through OpenEnv's capture proxy. The captured turns are
    grouped into sequences (`_chains_from_training_trace`), each scored by the row's teacher in one call, and each
    sequence becomes one [`RolloutSample`] whose `completion_mask` is the capture's loss mask.
    """

    def __init__(
        self,
        *,
        harness_session_factory: Callable[..., ResourceSessionFactory]
        | dict[str, Callable[..., ResourceSessionFactory]],
        max_session_failures_per_slot: int = 10,
        max_session_backoff_s: float = 16,
        mask_answer_start: bool = False,
        **loop_kwargs,
    ):
        super().__init__(**loop_kwargs)
        self._mask_answer_start = mask_answer_start
        sampling_kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
        }
        sampling_kwargs = {key: value for key, value in sampling_kwargs.items() if value is not None}
        sampling = training_sampling(sampling_kwargs)
        # With a dictionary, each row's `environment` field selects its factory
        if isinstance(harness_session_factory, dict):
            self._factories = {name: factory(sampling=sampling) for name, factory in harness_session_factory.items()}
        else:
            self._factories = {None: harness_session_factory(sampling=sampling)}

        self._session_pool = ThreadPoolExecutor(
            max_workers=max(1, self.max_concurrent_rollouts), thread_name_prefix="harness-session"
        )
        self._live_sessions: dict = {}
        self._max_session_failures_per_slot = max_session_failures_per_slot
        self._max_session_backoff_s = max_session_backoff_s
        self._consecutive_session_failures = 0

    async def _run_loops(self, stop_event) -> None:
        async def _close_live_sessions_on_stop() -> None:
            await stop_event.wait()

            def _close(session):
                if self._live_sessions.pop(session, False):
                    try:
                        session.close()
                    except Exception:
                        logger.warning("closing in-flight harness session on stop failed", exc_info=True)

            await asyncio.gather(*(asyncio.to_thread(_close, session) for session in list(self._live_sessions)))

        close_task = asyncio.create_task(_close_live_sessions_on_stop())
        try:
            await super()._run_loops(stop_event)
        finally:
            # Unblock other sessions before joining their threads, including on capture errors.
            stop_event.set()
            await close_task
            await asyncio.to_thread(self._session_pool.shutdown, wait=True)

    async def _generate_and_score(self, prompt_id: int, row: dict[str, Any]) -> list[RolloutSample]:
        model_version = self.model_version
        t_dispatch = time.monotonic()
        # OpenEnv sessions are synchronous; metrics stay on the event loop.
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(self._session_pool, self._run_session, row, prompt_id)
        if result is None:
            if not self._stop_event.is_set():
                # A persistent failure (harness server down, broken sandbox) would otherwise spin without producing
                # samples
                self._consecutive_session_failures += 1
                if (
                    self._consecutive_session_failures
                    >= self._max_session_failures_per_slot * self.max_concurrent_rollouts
                ):
                    raise RuntimeError(
                        f"{self._consecutive_session_failures} harness sessions in a row were unscorable; see the "
                        "warnings above for their errors."
                    )
                backoff = min(2 ** (self._consecutive_session_failures - 1), self._max_session_backoff_s)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except TimeoutError:
                    pass
            return []
        self._consecutive_session_failures = 0
        trace, env_reward, timed_out = result

        teacher_id, teacher_server_url = self._resolve_teacher_server_url(row)
        completion = _messages_from_trace(trace.to_trace_entries())
        chains = _chains_from_training_trace(trace)
        last = trace.turns[-1] if trace.turns else None
        tool_call_id = self.tokenizer.convert_tokens_to_ids("<tool_call>")
        if (
            self._mask_answer_start
            and chains
            and last
            and last.completion_token_ids
            and tool_call_id not in last.completion_token_ids
        ):
            # Experiment: leave out the first token of the final answer, where the teacher pushes against stopping
            input_ids, loss_mask = chains[-1]
            start = len(input_ids) - len(last.completion_token_ids)
            if loss_mask[start]:
                loss_mask = [*loss_mask[:start], 0, *loss_mask[start + 1 :]]
                chains[-1] = (input_ids, loss_mask)
                self._rates["harness/answer_start_masked"][0] += 1
            self._rates["harness/answer_start_masked"][1] += 1
        samples = []
        for input_ids, loss_mask in chains:
            if 1 not in loss_mask:
                continue
            # Positions before the first trained token are context only, so the teacher scores from there on
            start = loss_mask.index(1)
            prompt_ids, completion_ids = input_ids[:start], input_ids[start:]
            # Scoring sends the whole sequence and asks for one throwaway token. A teacher without room for that
            # rejects the request with a 400 that `_retry` retries for minutes before surfacing it without the cause.
            sequence_length = len(input_ids)
            max_model_len = self.teacher_max_model_lens[teacher_id]
            if max_model_len is not None and sequence_length >= max_model_len:
                raise ValueError(
                    f"Teacher {teacher_id!r} at {teacher_server_url} has max_model_len={max_model_len}, too short to "
                    f"score a {sequence_length}-token sequence (scoring needs one position past it). Serve every "
                    "teacher with a `--max-model-len` larger than the student's."
                )
            t_score = time.monotonic()
            teacher_topk_ids, teacher_topk_logprobs = await self._score_with_teacher(
                prompt_ids, completion_ids, teacher_server_url, self.teacher_model_names[teacher_id]
            )
            score_s = time.monotonic() - t_score

            full_teacher_ids = np.full((len(input_ids), self.teacher_top_k + 1), -1, dtype=np.int64)
            full_teacher_logprobs = np.full((len(input_ids), self.teacher_top_k + 1), -np.inf, dtype=np.float32)
            for i, (cand_ids, cand_lps) in enumerate(zip(teacher_topk_ids, teacher_topk_logprobs, strict=True)):
                full_teacher_ids[len(prompt_ids) + i, : len(cand_ids)] = cand_ids
                full_teacher_logprobs[len(prompt_ids) + i, : len(cand_lps)] = cand_lps

            self._push_rollout_metrics(
                completion_ids=[token for token, mask in zip(input_ids, loss_mask, strict=True) if mask],
                teacher_id=teacher_id,
                score_s=score_s,
                duration_s=time.monotonic() - t_dispatch,
            )
            samples.append(
                RolloutSample(
                    prompt=row["prompt"],
                    completion=completion,
                    input_ids=np.asarray(input_ids, dtype=np.int64),
                    completion_mask=np.asarray(loss_mask, dtype=np.int64),
                    teacher_topk_ids=full_teacher_ids,
                    teacher_topk_logprobs=full_teacher_logprobs,
                    model_version=model_version,
                    teacher_id=teacher_id,
                    prompt_id=prompt_id,
                    metrics={},
                )
            )
        self._rates["harness/turns_mean"][0] += len(trace.turns)
        self._rates["harness/turns_mean"][1] += 1
        self._rates["harness/sequences_mean"][0] += len(chains)
        self._rates["harness/sequences_mean"][1] += 1
        self._rates["harness/timed_out_ratio"][0] += timed_out
        self._rates["harness/timed_out_ratio"][1] += 1
        if env_reward is not None:
            # Logged only: the loss is the divergence to the teacher
            self._rates[f"harness/{teacher_id}/env_reward_mean"][0] += env_reward
            self._rates[f"harness/{teacher_id}/env_reward_mean"][1] += 1
        return samples

    def _run_session(self, row: dict[str, Any], prompt_id: int) -> tuple[TrainingTrace, float | None, bool] | None:
        """Run one session to completion from a pool thread and return its capture, verifier reward and timeout flag.

        Session failures and rejected captures of failed agents return `None` (no samples). Other invalid training
        captures stop the worker.
        """
        factory = self._factories[None] if None in self._factories else self._factories[row["environment"]]
        if self.lora_name is not None:
            # The agent sends the factory's model name on every call, and in vLLM's API an adapter is a model name:
            # point each new session at the policy version published now.
            factory.model = self._request_model
        try:
            session = factory.create(row["prompt"], seed=prompt_id, episode_id=uuid.uuid4().hex)
        except Exception:
            logger.warning("harness session create failed; no samples from this row", exc_info=True)
            return None
        self._live_sessions[session] = True
        try:
            if self._stop_event.is_set():
                return None
            if not isinstance(session, TrainableSession):
                raise CaptureContractError("harness distillation requires OpenEnv fetch_training_trace()")
            timed_out = False
            exit_code = 0
            try:
                exit_code = session.wait_for_completion()
            except TimeoutError:
                logger.warning("harness agent timed out; training captured turns, timed_out flagged")
                timed_out = True
            try:
                trace = session.fetch_training_trace()
            except (ValueError, TypeError, KeyError) as exc:
                # A session that exited non-zero already reported a failed rollout, whose capture may be
                # untrainable (e.g. fatal validation findings). Drop it like a transport failure; a malformed
                # capture from a successful rollout still stops the worker.
                if exit_code != 0:
                    logger.warning("capture of failed rollout (exit code %s) rejected: %s", exit_code, exc)
                    return None
                raise CaptureContractError(str(exc)) from exc
            verify = session.verify(_messages_from_trace(trace.to_trace_entries()))
            env_reward = float(verify.env_reward) if verify.env_reward is not None else None
            return trace, env_reward, timed_out
        except CaptureContractError:
            raise
        except Exception:
            if self._stop_event.is_set():  # in-flight sessions are closed on stop, so their failure is expected
                return None
            logger.warning("harness rollout failed; no samples from this row", exc_info=True)
            return None
        finally:
            if self._live_sessions.pop(session, False):
                try:
                    session.close()
                except Exception:
                    logger.warning("harness session close failed", exc_info=True)


class HarnessAsyncDistillationTrainer(AsyncDistillationTrainer):
    """
    [`experimental.async_distillation.AsyncDistillationTrainer`] whose rollouts are OpenEnv harness sessions, for
    example an off-the-shelf coding agent served by Harbor that runs its own loop in a sandbox.

    Each dataset row starts a session from the factory and lets the agent run to completion, sampling from the
    student's vLLM through OpenEnv's capture proxy. The captured turns are grouped into sequences: a turn that extends
    the previous one (the agent kept its whole history) joins its sequence, and any other turn starts a new one. The
    row's teacher (`teacher_id`, see `AsyncDistillationConfig.teacher_server_urls`) scores each sequence in one call,
    and each sequence becomes one training sample whose loss covers the tokens the capture marks trainable: the
    student's own completions, not the tool results. The verifier reward is logged, not trained on.

    A failed session yields no sample, and the next one waits first, doubling the wait up to 16 seconds. After 10 ×
    `max_concurrent_rollouts` failed sessions in a row, across all rollout slots, training stops with an error.

    The agent samples the full vocabulary (`top_p=1.0`, `top_k=0`, no `min_p`) with `repetition_penalty=1.0`, the only
    policy OpenEnv captures for training.

    Args:
        model (`str` or [`~transformers.PreTrainedModel`]):
            Student model to be trained, as in [`experimental.async_distillation.AsyncDistillationTrainer`].
        harness_session_factory (`Callable[..., ResourceSessionFactory]` or `dict[str, Callable[..., ResourceSessionFactory]]`):
            Callable returning an OpenEnv `ResourceSessionFactory`, for example
            `functools.partial(HarborSessionFactory, server_url, ...)`. It is called with `sampling=` built from the
            config's sampling parameters, so the agent samples with the student's training policy. It is called in the
            rollout process, so it must be picklable: a module-level function, a `functools.partial` or a callable
            class instance, not a lambda. With a dictionary, each row must carry an `environment` field selecting its
            factory by name, for example one Harbor server per domain.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset of tasks. Each row's `prompt` is passed to the factory's `create` to start a session on its task.
            With several teachers, each row selects one with its `teacher_id` field.
        args ([`experimental.async_distillation.AsyncDistillationConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*):
            Processing class used to process the data, as in
            [`experimental.async_distillation.AsyncDistillationTrainer`].
        callbacks (list of [`~transformers.TrainerCallback`], *optional*):
            List of callbacks to customize the training loop.
        optimizers (`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use.
        peft_config ([`~peft.PeftConfig`], *optional*):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    loop_cls = _HarnessRolloutLoop

    def __init__(
        self,
        model: str | PreTrainedModel,
        harness_session_factory: Callable[..., ResourceSessionFactory]
        | dict[str, Callable[..., ResourceSessionFactory]],
        train_dataset: Dataset | IterableDataset,
        args: AsyncDistillationConfig | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        *,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple = (None, None),
        peft_config: PeftConfig | None = None,
        mask_answer_start: bool = False,
    ):
        self._rollout_loop_kwargs = {
            "harness_session_factory": harness_session_factory,
            "mask_answer_start": mask_answer_start,
        }
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )
