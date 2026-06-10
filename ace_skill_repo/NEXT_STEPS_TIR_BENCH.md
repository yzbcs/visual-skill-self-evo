# Ace-Skill TIR-Bench Continuation Notes

Date: 2026-05-28
Workspace: `/home/sun/image_skill_thinker/ace_skill_repo`

## Current Status

Ace-Skill + TIR-Bench is now runnable end to end with DashScope API.

Confirmed working:

- TIR-Bench data is present under `benchmark/TIR-Bench`.
- `train_shuffled.json`, `test_shuffled.json`, `val_shuffled.json` are valid.
- `train_shuffled_doc_id_to_cluster.json` and `test_shuffled_doc_id_to_cluster.json` cover all train/test samples.
- Image references in train/test/val resolve under `benchmark/`.
- `memory_bank/tir-bench` has all `SKILL_cluster_0..4.md` and `experiences_cluster_0..4.json`.
- `run_ace_skill.sh` now uses the repo root correctly.
- `PYTHONPATH` is exported by `run_ace_skill.sh`.
- `MAX_SAMPLES` is supported by `run_ace_skill.sh`.
- DashScope chat and embedding APIs work.
- `code_interpreter` can load `original_image` and generate tool images.

Current remaining issue is model quality / runtime behavior, not basic wiring.

## Important Fixes Already Made

### `run_ace_skill.sh`

Fixed:

- `PROJECT_ROOT` now points to `ace_skill_repo`, not its parent.
- `PYTHONPATH="$PROJECT_ROOT/eval:$PROJECT_ROOT:${PYTHONPATH:-}"` is exported.
- API keys/endpoints can be passed through environment variables.
- model names can be overridden through environment variables.
- `MAX_SAMPLES` can be passed through environment variables.

### `eval/tools/code_interpreter.py`

Fixed:

- `self.work_dir` is converted to an absolute path:

```python
self.work_dir = os.path.abspath(self.work_dir)
```

Why this mattered:

- Before the fix, empty `code_interpreter.work_dir` produced a relative UUID directory.
- The tool generated code like `Image.open('uuid/original_image.png')`.
- The Jupyter kernel could not resolve that relative path reliably.
- This caused repeated `FileNotFoundError` before user code ran.

After the fix:

- `Image.open(...)` uses an absolute path.
- `FileNotFoundError` disappeared in `smoke_tir_dash2`.
- `tool_image_*.jpg` files are generated normally.

## DashScope Configuration

Only `DASHSCOPE_API_KEY` needs to be secret. Do not print it.

Use this setup before running:

```bash
cd /home/sun/image_skill_thinker/ace_skill_repo

export REASONING_API_KEY="$DASHSCOPE_API_KEY"
export REASONING_END_POINT="https://dashscope.aliyuncs.com/compatible-mode/v1"

export VERIFIER_API_KEY="$DASHSCOPE_API_KEY"
export VERIFIER_END_POINT="https://dashscope.aliyuncs.com/compatible-mode/v1"

export EXPERIENCE_EMBEDDING_API_KEY="$DASHSCOPE_API_KEY"
export EXPERIENCE_EMBEDDING_ENDPOINT="https://dashscope.aliyuncs.com/compatible-mode/v1"
export EXPERIENCE_EMBEDDING_MODEL="text-embedding-v2"
```

Model name notes:

- Ace-Skill default `Qwen3.5-35B-A3B` does not work on DashScope because DashScope exposes lowercase `qwen3.5-35b-a3b`.
- DashScope `text-embedding-3-small` does not exist.
- `text-embedding-v2` works and returns 1536 dimensions.
- `text-embedding-v3` and `text-embedding-v4` also work but return 1024 dimensions.

## Smoke Test Results

### `smoke_tir_dash`

First DashScope smoke test.

Result: half passed.

What worked:

- data load
- cluster mapping
- memory bank
- embedding
- chat model
- tool call
- output/log creation

Failure:

- `code_interpreter` failed to load `original_image.png` due relative work dir path.

This is now fixed.

### `smoke_tir_dash2`

Second DashScope smoke test after fixing `code_interpreter`.

Result: engineering smoke test passed.

Evidence:

- Log: `logs/smoke_tir_dash2.log`
- Output: `output/smoke_tir_dash2`
- `FileNotFoundError` disappeared.
- Absolute image paths appeared in code execution logs.
- Multiple `tool_image_*.jpg` files were generated.
- 4 rollouts completed for `jigsaw_840`.

Metric:

```text
pass@4 = 0.0
accuracy = 0.0
```

Interpretation:

- The pipeline works.
- The selected model/strategy did not solve this jigsaw sample.
- Some `CodeInterpreter` output timeouts remain because generated jigsaw search code is heavy.

## 5-Sample Model Comparison

Reported results:

```text
model                 completed  pass@1  pass@4  avg@1  avg@4  avg_turns  tool_timeouts  api_errors  notes
qwen3.5-35b-a3b       yes        0.4     0.4     0.4    0.25   8.15       148            5 HTTP      best so far; maze solved
qwen3-vl-flash        yes        0.2     0.2     0.2    0.05   5.05       72             0           solved maze only
qwen-vl-max-latest    yes        0.0     0.2     0.0    0.15   5.85       91             0           color_1192 recovered by pass@4
qwen-vl-plus-latest   no         0.0     0.0     0.0    0.0    0.0        0              400         max_tokens=16384 exceeds limit
```

Notes:

- Do not call `qwen3.5-35b-a3b` a pure text model here; DashScope accepted image inputs for it.
- `qwen-vl-plus-latest` is not proven unusable. It failed because the script uses `MAX_COMPLETION_TOKENS=16384`; this model appears to require `8192` or less.
- Tool timeouts are high. Avoid full runs until timeout / turn / rollout settings are controlled.

## Recommended Next Work

### 1. Make runtime knobs environment-overridable

Update `run_ace_skill.sh` so these can be controlled without editing the file:

```bash
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-16384}"
MAX_TURNS="${MAX_TURNS:-10}"
INFER_ROLLOUTS_PER_SAMPLE="${INFER_ROLLOUTS_PER_SAMPLE:-4}"
TRAIN_ROLLOUTS_PER_SAMPLE="${TRAIN_ROLLOUTS_PER_SAMPLE:-4}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-32}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-8}"
```

Reason:

- Needed to fairly retest `qwen-vl-plus-latest` with `MAX_COMPLETION_TOKENS=8192`.
- Useful to reduce cost and tool timeout noise.

### 2. Retest `qwen-vl-plus-latest`

After adding `MAX_COMPLETION_TOKENS` override:

```bash
REASONING_MODEL_NAME="qwen-vl-plus-latest" \
VERIFIER_MODEL_NAME="qwen-vl-plus-latest" \
EXPERIENCE_MODEL_NAME="qwen-vl-plus-latest" \
MAX_COMPLETION_TOKENS=8192 \
MAX_SAMPLES=5 \
RUN_ID=tir-bench-dash \
INF_ID=cmp_qwenvl_plus_5_tok8192 \
bash run_ace_skill.sh infer
```

Record:

- completion status
- pass@1/pass@4
- average@1/average@4
- average turns
- API errors
- tool timeouts

### 3. Run 20-sample check on current best model

Current best candidate: `qwen3.5-35b-a3b`.

Use:

```bash
REASONING_MODEL_NAME="qwen3.5-35b-a3b" \
VERIFIER_MODEL_NAME="qwen3.5-35b-a3b" \
EXPERIENCE_MODEL_NAME="qwen3.5-35b-a3b" \
MAX_SAMPLES=20 \
RUN_ID=tir-bench-dash \
INF_ID=qwen35_20 \
bash run_ace_skill.sh infer
```

Before running 20 samples, consider reducing parallelism if the machine/API becomes noisy:

```bash
INFER_NUM_WORKERS=8
```

### 4. Analyze failures by cluster/source

For each run, summarize:

```text
doc_id | data_source | cluster | accuracy | turns | final_answer | failure_type
```

Failure type should be one of:

- model_answer_wrong
- code_interpreter_timeout
- api_http_error
- api_empty_content
- verifier_issue
- local_code_issue

## Useful Files

Main logs/results:

- `logs/smoke_tir_dash.log`
- `logs/smoke_tir_dash2.log`
- `output/smoke_tir_dash`
- `output/smoke_tir_dash2`

Model comparison outputs should be under:

- `output/cmp_qwen35_5`
- `output/cmp_qwen3vl_flash_5`
- `output/cmp_qwenvl_max_5`
- `output/cmp_qwenvl_plus_5`

Core code paths:

- `run_ace_skill.sh`
- `eval/tools/code_interpreter.py`
- `eval/engine/api_caller.py`
- `eval/engine/api_tool_handler.py`
- `eval/api_utils.py`
- `eval/prepare_tir_bench.py`

Dataset:

- `benchmark/TIR-Bench/train_shuffled.json`
- `benchmark/TIR-Bench/test_shuffled.json`
- `benchmark/TIR-Bench/val_shuffled.json`
- `benchmark/TIR-Bench/train_shuffled_doc_id_to_cluster.json`
- `benchmark/TIR-Bench/test_shuffled_doc_id_to_cluster.json`

Memory bank:

- `memory_bank/tir-bench`
- `memory_bank/tir-bench-dash`

## Current Git / Workspace Notes

The worktree is dirty.

Known intentional code edits:

- `run_ace_skill.sh`
- `eval/tools/code_interpreter.py`
- `eval/prepare_tir_bench.py` added
- `.gitignore` added

There are many UUID-named directories in the repo root. These are `code_interpreter` work directories created after `self.work_dir` was converted to an absolute path while `code_interpreter.work_dir` was empty. They are runtime artifacts, not source files.

Recommendation:

- Add a stable non-repo work dir for `code_interpreter`, for example:

```yaml
code_interpreter:
  work_dir: "/tmp/ace_skill_code_interpreter"
  output_timeout: 30
```

- Or adjust `CodeInterpreter.__init__` so empty `work_dir` falls back to `/tmp/code_interpreter` before `abspath`.
- After confirming no process is using them, clean the UUID runtime directories from the repo root.

Do not delete user/source changes blindly. Check `git status --short` first.

## Do Not Do Yet

- Do not run full TIR-Bench.
- Do not start training.
- Do not commit runtime artifacts.
- Do not print API keys.

Run full evaluation only after:

- `qwen-vl-plus-latest` is fairly retested with `MAX_COMPLETION_TOKENS=8192`, and
- `qwen3.5-35b-a3b` 20-sample run looks stable enough.
