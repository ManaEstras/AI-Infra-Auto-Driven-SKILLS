# AI-Infra-Auto-Driven-SKILLS (Curated Profiler & Capacity Fork)

A curated, sanitized fork of [`BBuf/AI-Infra-Auto-Driven-SKILLS`](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) (upstream baseline preserved on branch `upstream-main` at `6df1927a`).

This fork retains only the **4 high-value, pure Python standard-library skills** for LLM Torch Profiler trace triage, layer-level pipeline breakdown, Perfetto visualization enhancement, and serving memory/capacity planning.

## Curated Skills

| Skill | Purpose |
| --- | --- |
| [`llm-torch-profiler-analysis`](skills/llm-torch-profiler-analysis/) | Analyze existing Torch Profiler Chrome traces (`.json` / `.json.gz`) or trigger HTTP profiler captures across SGLang, vLLM, TensorRT-LLM, and TokenSpeed; produces kernel attribution, overlap-opportunity, and fusion-pattern tables. |
| [`llm-pipeline-analysis`](skills/llm-pipeline-analysis/) | Segment Chrome traces into cold-start vs steady-state forward passes, per-layer wall/sum timings, representative kernel flows, layer diffs, and Perfetto time ranges (includes `hy_v4`, `dsv41`, `mla_dsa`, `kimi_k3`, and generic profiles). |
| [`torch-profiler-layer-track`](skills/torch-profiler-layer-track/) | Inject verified `L0/L1/...` layer navigation guides and compact hundreds of CUDA Graph GPU stream rows into at most 10 reversible synthetic lanes for Perfetto. |
| [`llm-serving-capacity-planner`](skills/llm-serving-capacity-planner/) | Parse SGLang and vLLM V1 startup logs (plus optional `nvidia-smi` / `config.json`) to break down HBM usage (weights, KV cache, CUDA Graph, overhead) and estimate max concurrency. |

## Sanitization Changes vs Upstream (`upstream-main`)

- **Trimmed scope**: Removed the other 7 skills (`llm-serving-auto-benchmark`, `model-compute-simulation`, `sglang-prod-incident-triage`, `sglang-model-day0-support`, `model-architecture-diagram`, `sglang-explainer-video`, and the 40.1 MB `model-pr-optimization-history/` archive) along with unrelated drafts, prompts, and tests to keep the repository lean and avoid false skill triggers.
- **Removed hardcoded host scripts**: Deleted `skills/llm-torch-profiler-analysis/scripts/run_vllm_torch_profile_host.sh` and `skills/llm-torch-profiler-analysis/scripts/run_sglang_torch_profile_host.sh` (which hardcoded personal container names/paths and `docker rm -f` / `pkill -f`).
- **Large-reference guardrail**: Updated `skills/llm-torch-profiler-analysis/SKILL.md` to enforce keyword/grep partial retrieval only for `references/fuse-overlap-catalog.md` (1.23 MB) and disallow full-file loading.
- **Zero external Python dependencies**: All scripts across the 4 retained skills use the Python standard library only (`torch-profiler-layer-track` requires Python 3.10+).

## Install

Copy or symlink the 4 skill directories into your agent skill directory:

```bash
SKILL_DIR=~/.cursor/skills   # or your personal agent store skills/ directory
mkdir -p "$SKILL_DIR"
for s in llm-torch-profiler-analysis llm-pipeline-analysis torch-profiler-layer-track llm-serving-capacity-planner; do
  cp -R "skills/$s" "$SKILL_DIR/$s"
done
```

## Tests

```bash
python3 -m pytest -q
```

## Source Contracts

See [`docs/upstream-source-contracts.md`](docs/upstream-source-contracts.md) for pinned upstream framework commits and profiler API contracts referenced by the retained skills.
