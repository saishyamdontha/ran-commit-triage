# ran-commit-triage

Can a local LLM route code changes in a real 5G RAN codebase to the right component, and does it beat what a team could build from its own history?

**Data:** the git history of [OpenAirInterface](https://gitlab.eurecom.fr/oai/openairinterface5g) (5G NR, 2022 onwards). Each commit is labelled with the one component that all its changed files belong to (PHY, MAC, RLC/PDCP/SDAP, RRC, NAS, Interfaces such as F1AP/E1AP/NGAP, FAPI, RF drivers, CI/build): 7,499 commits. Commits touching several components are dropped.

**Time split:** methods learn only from commits before 2025-06-01 (4,716) and are tested on 270 later commits, 30 per component, like a real triage tool.

## Results (llama3.1:8b via Ollama, temperature 0)

| method | accuracy (95% CI) | macro-F1 | commits with no component keyword (n=90) | cost per commit |
|---|---|---|---|---|
| keyword rules | 50.4% (44.4-56.3) | 59.4% | 0% | none |
| classifier trained on past commits (TF-IDF + logistic regression) | **70.7%** (65.6-76.3) | 71.8% | 48.9% | none |
| LLM, zero-shot | 55.9% (50.0-62.2); 62.6% if sub-component answers such as "F1AP" are accepted | 55.8% | 40.0% | 412 tokens, 0.09 s |
| LLM + 6 most similar past commits | **70.7%** (65.2-75.9) | 70.9% | 51.1% | 528 tokens, 0.13 s |

**Findings**
1. **On its own, the LLM loses to a simple classifier trained on the project's history** (55.9-62.6% vs 70.7%).
2. **Showing the LLM similar past commits brings it level, not ahead** (70.7% each). The value comes from the project's own history; the LLM adds cost (528 tokens per commit).
3. **Agreement is useful.** When the classifier and the LLM with history agree (67.0% of commits), they are right 86.7% of the time. Automating only those and sending the other 33% to an engineer is a practical design.
4. 18 of the zero-shot LLM's 20 non-answers were correct sub-component names (e.g. "F1AP" for Interfaces), so output format, not knowledge, caused most of them. Both strict and lenient scores are reported.

## Run
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install scikit-learn numpy
git clone --filter=blob:none --no-checkout https://github.com/OPENAIRINTERFACE/openairinterface5g.git ~/data/openairinterface5g
python build_dataset.py ~/data/openairinterface5g data/commits.jsonl
python triage.py --methods keywords tfidf llm_zero llm_retrieval --model llama3.1:8b
python analyze.py
```
Because the history keeps growing, a fresh clone gives slightly different counts.

## Limitations
- Labels come from file paths and inputs are commit messages, not bug reports; some commits are genuinely ambiguous.
- One codebase, one small local model, one prompt; 270 test commits give confidence intervals of about +/-5 points.
- The lenient score uses an alias list written after seeing the outputs, so it is reported next to the strict score, not instead of it.
