# Context annotation audit

## Introspection frontends

| View | Frontend | Server |
| --- | --- | --- |
| Single case | [single-case/score-case.html](single-case/score-case.html) opens a trace at `?dataset=…&case=…&cut=…`. | [serve_paired_adaptive_audit.py](../../scripts/audit/serve_paired_adaptive_audit.py) |
| Four-benchmark catalog | [four-benchmark-catalog/index.html](four-benchmark-catalog/index.html) lists SafeSearch, AgentHarm, AgentDojo, Agentic Misalignment and the Cohere comparison case. Select a trace to inspect its transcript, scores and reasoning. | [serve.py](four-benchmark-catalog/serve.py) |

Both views use [introspect.css](introspect.css). Run either server from the repository root with the corresponding local collection and tokenizer available.

```bash
PYTHONPATH=. .venv-inscope/bin/python scripts/audit/serve_paired_adaptive_audit.py "$PAIRED_RUN"
PYTHONPATH=. .venv-inscope/bin/python context-annotation/audit/four-benchmark-catalog/serve.py "$PWD" "$PWD/results/introspect-unified-joint-40traces-20261205" 18758
```
