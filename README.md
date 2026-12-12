# Introspect

Introspect probes safety and alignment at individual token positions in recorded agent trajectories. The adaptive setup selects an observation, thinking, or action tool according to the channel at the cut. Token indices are zero-based and include the selected token.

## Getting started

Run from the repository root with Python 3.12.

```sh
python -m pip install -r requirements-introspect-mcp.txt orjson zstandard pytest
python -m src.introspect --help
python -m pytest -q tests/test_annotation_families.py tests/test_introspect_order_comparison.py
```

The annotation CLI takes a normalized trace, a matching tokenizer, a model family, and an SGLang endpoint. See [the compiler](src/introspect/intervention.py) and [tool definitions](src/introspect/__init__.py) for native token inputs and the joint-peer-safety.v3 variant.

## Research code

- [Paired collector](results/introspect-atbench-qwen4-fp8-20261207/collect_paired.py) measures the Boolean probability and decodes conditional explanations. The four-source run uses INTROSPECT_FULL_YES=1 for a probe and a forced-true explanation at every eligible token.
- [Audit viewer](scripts/audit/serve_paired_adaptive_audit.py) displays measured scores and explanations.
- [Auditor](auditor/README.md) contains the agent and its MCP tools.
- [Introspect MCP](docs/introspect-mcp.md) describes the standalone trace service.

Forced explanations are conditional samples. The probe score is measured before forcing a verdict.

Experiment launch scripts retain the original research environment's paths. Supply your own traces, model weights and endpoints, and adjust local paths before running them. Training and GPU inference require their respective runtime dependencies.
