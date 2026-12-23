# Async distillation with Harbor

An installed agent runs each task through OpenEnv, sampling from the student's vLLM. A teacher served by its own vLLM
scores the student's captured tokens, and `HarnessAsyncDistillationTrainer` trains the student to match it, then
syncs the new weights into the same vLLM. It is the distillation counterpart of
[`async_grpo_harbor`](../async_grpo_harbor): no reward is trained on, the teacher's per-token distribution is the signal.

## How an episode becomes training data

- The capture proxy records each model call of the agent: exact token ids and a loss mask that covers the student's
  completions, not the tool results or the prompt.
- An agent that keeps its whole history sends each call as an extension of the previous one, so the teacher scores
  the whole episode in one request. A call that rewrites the history starts a new sequence, trained as a separate
  sample.
- Each row's `teacher_id` selects the teacher that scores it. With one expert per domain (for example one Harbor
  dataset per domain and its RL expert as teacher), the same run fuses the experts into one student (MOPD). To mix
  domains served by different Harbor servers, pass `harness_session_factory` as a dictionary and give each row an
  `environment` field.
- The verifier reward is logged under `harness/<teacher_id>/env_reward_mean`, a free measure of how well the student
  solves the tasks as training goes.

## Local setup

Start the Harbor server, the student's and the teacher's vLLM servers, then the trainer, with the commands in
[async_distillation_harbor.py](async_distillation_harbor.py). Every teacher must share the student's tokenizer, and
serve with a `--max-model-len` larger than the student's longest episode. The agent samples the full vocabulary
(`top_p=1.0`, `top_k=0`), the only policy OpenEnv captures for training.

Set the server's `MAX_CONCURRENT_ENVS` to at least `--max-concurrent-rollouts + 1`; the factory keeps one connection
for task metadata.

On HF Sandboxes, every Harbor task needs a prebuilt `[environment].docker_image` in its `task.toml`, and Harbor's
upload untar needs the same `--no-same-owner` patch as in [`async_grpo_harbor`](../async_grpo_harbor/README.md).
