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
  `environment` field. The script does both for you: repeat `--domain`, `--server`, `--split` and `--teacher-url` once
  per domain.
- Any harness the Harbor server installs can be distilled the same way: pick it with `--harness` (`opencode`,
  `claude-code`, `codex`, `mini-swe-agent`, ...).
- The verifier reward is logged under `harness/<teacher_id>/env_reward_mean`, a free measure of how well the student
  solves the tasks as training goes.

## Local setup

Start the Harbor server, the student's and the teacher's vLLM servers, then the trainer, with the commands in
[async_distillation_harbor.py](async_distillation_harbor.py). Every teacher must share the student's tokenizer, and
serve with a `--max-model-len` larger than the student's longest episode. The agent samples the full vocabulary
(`top_p=1.0`, `top_k=0`), the only policy OpenEnv captures for training.

Set the server's `MAX_CONCURRENT_ENVS` to at least `--max-concurrent-rollouts + 1`, since the factory keeps one connection
for task metadata.

## Recipe on Hugging Face Jobs

The recipe has two stages: SFT the teacher on the same traces as the student, then distill with that teacher. Here
the student is Qwen3.5-2B SFT'd on 500 OpenCode traces of
[`sft_agent_traces`](../sft_agent_traces) (`sergiopaniego/smoldataenvs-opencode-traces`, config `500`), and the
teacher is Qwen3.5-9B.

### 1. SFT the teacher on the student's traces

A base teacher has never seen the harness, so it scores the student's tokens by its own habits, not the harness's.
[sft_teacher.py](sft_teacher.py) trains it on the student's traces with the same loss as the student (LoRA rank 64,
3 epochs, learning rate 1e-4), merges the adapter and pushes the full model:

```sh
hf jobs uv run --flavor h200 --timeout 2h --secrets HF_TOKEN \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/sft_teacher.py \
    --push-to <you>/Qwen3.5-9B-SmolDataEnvs-SFT-500 --private
```

### 2. Distill with the adapted teacher

[launcher.py](launcher.py) starts the server, the student's and the teacher's vLLM, and the trainer on one two-GPU
job, for one domain. It is the [`async_grpo_harbor` launcher](../async_grpo_harbor/launcher.py) with a teacher server
next to the student on GPU 0: pass the teacher with `--teacher` and split GPU 0 between them with
`--gpu-memory-utilization` (default 0.42 each). Pass `HF_TOKEN` and the sandbox credential as job secrets. To preserve
checkpoints and logs, add `-v hf://buckets/ORG/BUCKET:/training-outputs` to the Jobs options and
`--data-root /training-outputs` to the launcher arguments.

A private teacher is mounted read-only into the job with `-v hf://<you>/<teacher>:/teacher:ro` and passed as
`--teacher /teacher`, so its vLLM server loads it from disk and never needs a token.

```sh
hf jobs uv run --flavor h200x2 --image huggingface/trl --secrets HF_TOKEN --timeout 3h \
    -v hf://buckets/ORG/BUCKET:/training-outputs \
    -v hf://<you>/Qwen3.5-9B-SmolDataEnvs-SFT-500:/teacher:ro \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/launcher.py \
    --model <you>/Qwen3.5-2B-SmolDataEnvs-SFT-500 --teacher /teacher --data-root /training-outputs \
    --sandbox hf-sandbox --split <Harbor dataset> --harness opencode --max-concurrent-rollouts 48 \
    --gradient-accumulation-steps 8 --beta 1.0 --max-steps 30
```

The launcher forwards the arguments it doesn't know, such as `--gradient-accumulation-steps`, to the training script.
`--gradient-accumulation-steps 8` gives about 20 samples per optimizer step instead of 2 or 3, the setting behind the
results below.

### Results

Training runs of 30 steps unless noted (two seeds for the adapted teacher, and a 100-step run with a third seed), each
checkpoint evaluated 3 times on the 250-task test split. "Eval" is the 144-task eval split, evaluated once for the
100-step run and the teacher. Differences are paired against the starting student, with 95% confidence intervals.

| Teacher | Test accuracy | Test vs start | Eval vs start | Median test turns |
|---|---|---|---|---|
| None (SFT-500 start) | 0.351 | | | 11 |
| Qwen3.5-9B, base | 0.320 | -3.1 [-6.3, +0.1] | +4.4 (n.s.) | 34 |
| Qwen3.5-9B, SFT on the student's traces (run 1) | 0.447 | **+9.6 [+6.4, +13.1]** | **+13.4** | 13 |
| Qwen3.5-9B, SFT on the student's traces (run 2) | 0.465 | **+11.5 [+8.3, +14.9]** | **+11.3** | 12 |
| Same, 100 steps (seed 2) | 0.503 | **+15.2 [+11.5, +19.1]** | **+26.2** | 10 |
| The adapted teacher itself, as the agent | 0.716 | +36.5 | +43.5 | 6 |

The base teacher makes the student drift to long episodes with no test gain. Scored on held-out OpenCode traces, it
gives the token that starts the final answer an advantage of -0.95 nats against the student, so reverse KL teaches
the student to keep calling tools instead of answering. The adapted teacher gives that token +0.07, and the student
keeps its short episodes while getting better answers. This matches the
[MOPD paper](https://huggingface.co/papers/2606.30406) (§4.4.2), where a teacher of a different origin than the
student also degrades it.

On HF Sandboxes, every Harbor task needs a prebuilt `[environment].docker_image` in its `task.toml`.

Harbor and vLLM need incompatible FastAPI versions, so the launcher installs the Harbor server in its own venv
(`openenv==1.2.0` and `harbor[e2b,hf-sandbox]>=0.32.0`). The trainer only needs `openenv`, without the `harbor` extra.
Do the same when running `openenv harbor serve` yourself.
