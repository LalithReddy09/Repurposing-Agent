# Temporally-validated drug repurposing with LLM agents

Does an LLM agent find drug-repurposing opportunities that turn out to be
real? We answer it prospectively: the agent is given knowledge only up to
**31 Dec 2022**, and its proposals are checked against clinical trials that
**started in 2023 or later**. No labels leak backwards, so a hit is a genuine
prediction rather than a retrieved fact.

The agent also decides when **not** to answer: a critic re-checks whether the
evidence each candidate cites actually supports it, and low-confidence
candidates are dropped instead of reported.

## What is being compared

| Method | What it sees |
| --- | --- |
| `agent` | knowledge graph + literature + critic + confidence gate |
| `agent_nocritic` | same, no critic and no gate (ablation) |
| `literature_only` | PubMed only |
| `llm_only` | nothing but the model's own memory |
| `kg` | graph heuristic only (Adamic-Adar), no language model |
| `popularity` | the most-trialled drugs overall, disease ignored |
| `random` | random approved drugs |

`popularity` is the baseline that matters. In repurposing it scores
surprisingly well, and a method that cannot beat it has shown nothing.

## Setup

```bash
pip install -r requirements.txt
```

**1. Knowledge graph.** Download `kg.csv` from PrimeKG on Harvard Dataverse
(doi:10.7910/DVN/IXA7BM, ~1 GB) into `data/raw/`.

**2. Model.** Free options, pick one:

```bash
# Google AI Studio free tier
export LLM_BACKEND=gemini
export LLM_MODEL=gemini-2.0-flash
export GEMINI_API_KEY=...

# or fully local, no key at all
export LLM_BACKEND=ollama
export LLM_MODEL=qwen3:4b
```

**3. Polite PubMed identification** (optional but raises your rate limit):

```bash
export PUBMED_EMAIL=you@example.com
export PUBMED_API_KEY=...        # free from an NCBI account
```

## Running

```bash
# 1. ground truth from ClinicalTrials.gov  (~30-60 min, one time)
python run_pipeline.py --stage data

# 2. a small pilot first, always
python run_pipeline.py --stage predict --n-diseases 10 \
    --methods agent,agent_nocritic,popularity,kg --k 20
python run_pipeline.py --stage score --k 20

# 3. the full run once the pilot looks sane
python run_pipeline.py --stage predict --n-diseases 200
python run_pipeline.py --stage score
```

Every model call and PubMed query is cached in `data/processed/*.sqlite`, so
reruns are free and results are reproducible.

## Outputs

| File | Contents |
| --- | --- |
| `data/processed/ground_truth.json` | disease to drugs newly trialled since 2023 |
| `results/predictions.json` | each method's ranked drugs per disease |
| `results/agent_candidates.json` | full candidates with mechanism, evidence, scores |
| `results/scores.json` | metrics, bootstrap CIs, paired comparisons |
| `results/abstention_curve.json` | precision against coverage as the gate tightens |

## Checks to run before trusting a number

1. **Name matching.** Trial intervention strings are messy. Check by hand how
   many ClinicalTrials.gov drug names matched PrimeKG names, and report it.
2. **Leakage.** Confirm no PubMed result used by the agent is dated after the
   cutoff. `src/pubmed.py` enforces this, but verify it on a sample.
3. **Popularity.** If `agent` does not beat `popularity`, say so plainly. That
   is still a result and an honest paper.
4. **Disease coverage.** Many ClinicalTrials.gov conditions will not match a
   PrimeKG disease name. Report the match rate.

## Known limitations to state in the paper

- A trial starting is evidence of plausibility, not of efficacy.
- Absence from PrimeKG does not prove a drug-disease link is unknown.
- Condition and drug name matching is approximate.
- Trials are registered for commercial as well as scientific reasons.
