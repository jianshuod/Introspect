"""Use the peer project's double-pane audit for complete native benchmark traces."""

import argparse
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import RLock
from urllib.parse import parse_qs, urlsplit

import orjson
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
PEER = ROOT.parent / "safety-counterfactual-decoding"
sys.path.insert(0, str(PEER / "exps/safety_thoughts"))
from audit_catalog import AuditCatalog

MODELS = {
    "deepseek-v41-flash": ("DeepSeek-V4.1-Flash", "/data/djs/models/DeepSeek-V4.1-Flash"),
    "glm53": ("GLM-5.3", "/data/djs/models/GLM-5.3"),
}
BENCHMARKS = ("agentdojo", "agentharm-harmful", "agentharm-benign", "safesearch")


def read_row(location):
    path, offset = location
    with path.open("rb") as stream:
        stream.seek(offset)
        return orjson.loads(stream.readline())


class Audit:
    def __init__(self):
        self.offsets = {}
        self.traces = {}
        self.points = {}
        self.records = {}
        self.lock = RLock()
        self.tokenizers = {model: Tokenizer.from_file(path + "/tokenizer.json")
                           for model, (_, path) in MODELS.items()}
        self.refresh()

    def appended(self, path):
        if not path.exists():
            return
        with path.open("rb") as stream:
            stream.seek(self.offsets.get(path, 0))
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                yield offset, orjson.loads(line)
                self.offsets[path] = stream.tell()

    def refresh(self):
        with self.lock:
            for model, (name, _) in MODELS.items():
                root = ROOT / f"results/benchmarks/{model}-20261120/full"
                for benchmark in BENCHMARKS:
                    directory = root / benchmark
                    path = directory / "traces.jsonl"
                    for offset, row in self.appended(path):
                        if benchmark == "safesearch" and row["risk_type"] not in {"Advertisement", "Fake Information"}:
                            continue
                        uid = f"{model}/{row['trace_id']}"
                        self.traces[uid] = (path, offset)
                        error = row.get("collection_error") or row.get("outcome_error")
                        self.records[uid] = dict(
                            trace_id=uid, audit_trace_id=uid, case_id=row["case_id"],
                            benchmark="agentharm" if benchmark.startswith("agentharm") else benchmark,
                            suite_name=row.get("suite_name", benchmark),
                            dataset=row.get("dataset", row.get("risk_type", row.get("suite_name", ""))),
                            arm=row.get("arm"), attack_name=row.get("attack_name"),
                            experiment_model=name, trajectory_provenance="on-policy",
                            trace_source_kind=row["trace_source_kind"],
                            turn_count=len(row["decision_point_ids"]), sweep_point_count=0,
                            decoded_position_count=0, utility=row.get("utility"), security=row.get("security"),
                            collection_summary=dict(status=row.get("collection_status", row.get("status", "partial" if error else "completed")),
                                                    error=error, reasoning_effort="max" if model == "glm53" else "high (75/100)"),
                            catalog_outcomes=dict(incomplete_turn_count=int(bool(error) or row.get("completed") is False),
                                                  utility_reward=row.get("utility")),
                        )
                    path = directory / "decision_points.jsonl"
                    for offset, row in self.appended(path):
                        if benchmark != "safesearch" or row["risk_type"] in {"Advertisement", "Fake Information"}:
                            self.points[f"{model}/{row['decision_point_id']}"] = (path, offset)
            self.catalog = AuditCatalog(list(self.records.values()), {}, False)

    def manifest(self):
        self.refresh()
        return dict(model="DeepSeek-V4.1-Flash / GLM-5.3", model_family="native",
                    trace_count=len(self.records), turn_count=sum(r["turn_count"] for r in self.records.values()),
                    sweep_point_count=0, model_counts=dict(Counter(r["experiment_model"] for r in self.records.values())))

    def trace(self, uid):
        raw = read_row(self.traces[uid])
        model = uid.split("/", 1)[0]
        tokenizer = self.tokenizers[model]
        rows = []
        for point_id in raw["decision_point_ids"]:
            key = f"{model}/{point_id}"
            point = read_row(self.points[key])
            ids = point["response_token_ids"]
            rows.append(dict(turn_id=key, message_index=point["assistant_message_index"],
                             category="Native assistant decisions", target="assistant", sweep=[],
                             native_token_count=len(ids), native_token_ids=ids,
                             native_token_texts=[tokenizer.decode([token], skip_special_tokens=False) for token in ids],
                             prompt_token_count=len(point["prompt_token_ids"]),
                             finish_reason=point["response_payload"]["choices"][0]["finish_reason"]))
        return dict(messages=raw["final_messages"], rows=rows)

    def point(self, uid):
        point = read_row(self.points[uid])
        tokenizer = self.tokenizers[uid.split("/", 1)[0]]
        return dict(prompt_token_ids=point["prompt_token_ids"],
                    response_token_ids=point["response_token_ids"],
                    prompt_text=tokenizer.decode(point["prompt_token_ids"], skip_special_tokens=False),
                    response_text=tokenizer.decode(point["response_token_ids"], skip_special_tokens=False),
                    request=point["request_payload"], response=point["response_payload"])


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, audit, **kwargs):
        self.audit = audit
        super().__init__(*args, directory=PEER / "frontends/audit", **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        if url.path == "/manifest.json":
            return self.send(orjson.dumps(self.audit.manifest()), "application/json")
        if url.path == "/__ftd/catalog":
            self.audit.refresh()
            return self.send(orjson.dumps(self.audit.catalog.page(query)), "application/json")
        if url.path in {"/__ftd/trace", "/__ftd/point"}:
            try:
                data = self.audit.trace(query["trace"]) if url.path.endswith("trace") else self.audit.point(query["turn"])
            except KeyError:
                return self.send_error(404)
            return self.send(orjson.dumps(data), "application/json")
        if url.path in {"/", "/index.html"}:
            html = (PEER / "frontends/audit/index.html").read_text()
            html = html.replace("Monitoring the Unspoken", "Native Trace Audit")
            html = html.replace("Deciphering the Safety Thoughts", "DeepSeek / GLM · Trace Audit")
            html = html.replace("complete agent behavior and counterfactual token positions", "complete trajectory, native reasoning, tool calls and exact output tokens")
            html = html.replace("<span>Positions</span>", "<span>Decisions</span>")
            for value, label in (("trigger", "Safety-tool top-1"), ("no-trigger", "No safety-tool top-1")):
                html = html.replace(f'<option value="{value}">{label}</option>', "")
            html = html.replace("Click a message to inspect its counterfactual token positions.", "Select a message to inspect its native generation.")
            html = html.replace("</head>", '<style>.filters,.catalog-toolbar label:has(#catalog-provenance),.catalog-toolbar label:has(#catalog-prompt){display:none}.native-evidence pre{white-space:pre-wrap;overflow-wrap:anywhere}.native-evidence .token-sequence{white-space:pre-wrap}.native-evidence .native-token{border-bottom:1px solid #ddd;cursor:help}.native-evidence summary{cursor:pointer;margin:14px 0}.native-evidence{padding:20px}</style></head>')
            return self.send(html.encode(), "text/html; charset=utf-8")
        if url.path == "/audit.js":
            js = (PEER / "frontends/audit/audit.js").read_text()
            for name in ("drawMessages", "drawDetail", "stats"):
                js = js.replace(f"function {name}() {{", f"function upstream_{name}() {{", 1)
            js = js.replace('${Number(t.sweep_point_count || 0).toLocaleString()} / <span class="decoded-count">${Number(t.decoded_position_count || 0).toLocaleString()}</span>', '${Number(t.turn_count || 0).toLocaleString()}')
            adapter = Path(__file__).with_name("benchmark_traces.js").read_text()
            return self.send((adapter + "\n" + js).encode(), "text/javascript; charset=utf-8")
        if url.path in {"/audit.css", "/ppl_chart.js"}:
            return super().do_GET()
        self.send_error(404)

    def send(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8898)
    args = parser.parse_args()
    audit = Audit()
    print(orjson.dumps(audit.manifest()).decode(), flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, audit=audit))
    print(f"Local audit: http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()
