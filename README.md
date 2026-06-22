# temperature-chaos

A tiny CLI for probing how generation changes as sampling temperature changes.

The idea is simple: run the same prompt several times at a set of temperatures, then measure how much the outputs vary.

## Install

```bash
pip install -e .
```

## Example

```bash
temperature-chaos --model meta-llama/Llama-3.1-8B-Instruct \
  --prompt "Write a haiku about AI" \
  --runs 15 \
  --temps 0.0 0.5 0.7 1.0 1.3
```

If you prefer to run it directly from Python during development:

```bash
python -m temperature_chaos --model sshleifer/tiny-gpt2 --prompt "Write a haiku about AI"
```

## What it does

For each temperature, the tool:

- generates multiple completions from the same prompt
- computes average output length
- counts unique words
- estimates repetition score
- estimates semantic diversity using pairwise word-overlap distance
- prints a compact table so temperatures are easy to compare

## Notes

- This first version uses Hugging Face Transformers and the text-generation pipeline.
- vLLM is not required, but the project is structured so it could be added later.
- Larger models may need a GPU and access permissions, depending on the model.

## Future improvements

- add a `--max-new-tokens` option for tighter control over output length
- add JSON output for downstream analysis
- add a heatmap or chart export for temperature comparisons
- support chat-template formatting for instruct models automatically
- add a `vLLM` backend for faster multi-run analysis on supported hardware
- add cached baselines so results can be compared across model versions
