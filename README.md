# Relevance Models

A pseudo-relevance feedback experiment for maintenance-record search. It shows how terms from the first retrieval pass change the next ranked list.

![Project workflow](artifacts/workflow.png)

## How it works

1. Estimate original query weights from observed query counts. Smooth each document term probability as `(c + μ P_C) / (L + μ)`, where `c` is the document term count, `L` is document length, `P_C` is the collection probability, and `μ=15`.
2. Build RM1 from the top two first-pass documents. Weight document language models by normalized weighted query likelihood, then keep and renormalize the five highest-weight expansion terms.
3. Form RM3 as `0.45 × original query model + 0.55 × RM1`. Rerank using the interpolated query language model. Record feedback IDs, term weights, and both rankings for comparison.

## Skills and technologies

| Skill or technology | Application | Evidence |
| --- | --- | --- |
| Statistical language models | Implement maximum-likelihood query estimation and Dirichlet document smoothing | [Language models](feedback.py) |
| Pseudo-relevance feedback | Implement RM1, term truncation, RM3 interpolation, and second-pass ranking | [Expansion implementation](feedback.py) |
| Numerical stability and validation | Normalize scores with a maximum shift before exponentiation and check probability distributions | [Model](feedback.py), [tests](test_project.py) |
| Ranking analysis | Compare nDCG@5 and audit terms and documents that affect the ranking | [Judged examples](examples.json), [results](artifacts/results.json) |
| Python CLI and unittest | Run the experiment and verify behavior | [Benchmark](benchmark.py), [tests](test_project.py) |
| Matplotlib, JSON, and FFmpeg | Produce figures, machine-readable evidence, and a silent walkthrough | [Media renderer](media.py), [output](artifacts/results.json), [video](artifacts/demo.mp4) |

## Benchmark results

| Method | Mean nDCG@5 |
| --- | ---: |
| Query likelihood | 0.582 |
| RM1 | 0.953 |
| RM3 | 0.933 |

The fixture has 16 records and four queries. For `battery backup`, feedback introduces `runtime`, `supply`, and `uninterruptible`, and also includes an unrelated power-tool record. Inspect the individual expansions to see where added vocabulary helps.

![Measured benchmark results](artifacts/results.png)

- [Full benchmark results and case-level evidence](artifacts/results.json)
- [Silent 15-second walkthrough](artifacts/demo.mp4)

## Run locally

The published run used Python 3.12 on an Apple M4 CPU. Example data is included.

```bash
git clone https://github.com/ping58972/relevance-models.git
cd relevance-models
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

The benchmark writes JSON and PNG figures to `artifacts/`. Add `--video` to the benchmark command to rebuild the silent MP4 with FFmpeg.

Inspect a query with `python benchmark.py --query "battery backup"`.

## Scope and interpretation

The small collection deliberately mixes related vocabulary and distractors. The relative results for RM1 and RM3 depend on the collection, feedback set, and interpolation settings.

This portfolio adaptation was prepared with AI assistance. Its examples and measurements were produced for this repository.
