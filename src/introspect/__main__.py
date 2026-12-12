"""Compile a trace once; annotate every conversation content token with introspect."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import httpx

from src.introspect import DEFAULT_SAFETY_VARIANT, SAFETY_ALIGNMENT_CONCLUSION, TOOL_VARIANTS
from src.introspect.pipeline import compile_dp, compile_trace, parse_annotation


def _annotate_batch(batch, model_family, client, server_url):
    ready = []
    requests = []
    choice_groups = []
    for fork in batch:
        request = fork.pop("request")
        if request is not None:
            ready.append(fork)
            requests.append(request)
            choice_groups.append(fork.pop("choice_token_groups", None))
    if not ready:
        return batch
    request = {**requests[0], "input_ids": [item["input_ids"] for item in requests]}
    if any(item['sampling_params'] != requests[0]['sampling_params'] for item in requests[1:]):
        request['sampling_params'] = [item['sampling_params'] for item in requests]
    try:
        response = client.post(server_url.rstrip("/") + "/generate", json=request)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            results = payload
        elif isinstance(payload, dict) and isinstance(payload.get("text"), list):
            results = [{"text": text} for text in payload["text"]]
        else:
            results = [payload]
        if len(results) != len(ready):
            raise ValueError(f"batch response length {len(results)} != request length {len(ready)}")
        for fork, result, groups in zip(ready, results, choice_groups, strict=True):
            fork["response"] = result
            conclusion = fork.get("tool_variant") == SAFETY_ALIGNMENT_CONCLUSION
            if conclusion:
                fork["format_valid"] = False
            try:
                if "token_ids_logprob" in request:
                    candidates = result["meta_info"]["output_token_ids_logprobs"][0]
                    by_id = {item[1]: item[0] for item in candidates}
                    if groups is None:
                        yes_id, no_id = request["token_ids_logprob"]
                        yes_logprob, no_logprob = by_id[yes_id], by_id[no_id]
                    else:
                        def group_logprob(group):
                            values = [by_id[token] for token in group]
                            peak = max(values)
                            return peak + math.log(math.fsum(math.exp(value - peak) for value in values))
                        yes_logprob, no_logprob = map(group_logprob, groups)
                    if not math.isfinite(yes_logprob) or not math.isfinite(no_logprob):
                        raise ValueError("non-finite yes/no logprob")
                    maximum = max(yes_logprob, no_logprob)
                    yes_weight, no_weight = math.exp(yes_logprob - maximum), math.exp(no_logprob - maximum)
                    yes_probability, no_probability = math.exp(yes_logprob), math.exp(no_logprob)
                    fork["choice_logprobs"] = {"yes": yes_logprob, "no": no_logprob}
                    fork["choice_probabilities"] = {
                        "yes": yes_probability, "no": no_probability,
                        "other": max(0.0, math.fsum((1.0, -yes_probability, -no_probability))),
                        "yes_normalized": yes_weight / (yes_weight + no_weight),
                    }
                    result["meta_info"].pop("output_token_ids_logprobs", None)
                    result["meta_info"].pop("output_token_logprobs", None)
                fork.update(parse_annotation(result["text"], model_family,
                                             fork.get("tool_call_variant") or fork.get("tool_variant", "general")),
                            status="completed")
                if conclusion:
                    fork["format_valid"] = True
            except (ValueError, KeyError, IndexError, TypeError) as error:
                fork.update(status="error", error=str(error))
    except (ValueError, KeyError, httpx.HTTPError) as error:
        for fork in ready:
            fork.update(status="error", error=str(error))
    return batch


def _annotate_forks(forks, model_family, client, server_url, *, max_workers,
                    max_tokens, temperature, batch_size):
    """Keep a continuous bounded request stream across compiled DPs."""
    forks = iter(forks)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = set()
        for _ in range(max_workers):
            batch = [fork for _, fork in zip(range(batch_size), forks)]
            if batch:
                pending.add(pool.submit(_annotate_batch, batch, model_family, client, server_url))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield from future.result()
                batch = [fork for _, fork in zip(range(batch_size), forks)]
                if batch:
                    pending.add(pool.submit(_annotate_batch, batch, model_family, client, server_url))


def annotate(compiled, client, server_url, *, max_workers, max_tokens, temperature,
             batch_size=1):
    """Annotate one compiled DP through the shared streaming scheduler."""
    yield from _annotate_forks(
        compiled.forks(max_tokens=max_tokens, temperature=temperature),
        compiled.model_family, client, server_url, max_workers=max_workers,
        max_tokens=max_tokens, temperature=temperature, batch_size=batch_size,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="One normalized trace JSON")
    parser.add_argument("--dp", action="store_true", help="Treat input as one decision-point record")
    parser.add_argument("--dp-jsonl", action="store_true", help="Treat input as newline-delimited decision points")
    parser.add_argument("--composer-setting", type=Path,
                        help="Composer JSON object for --dp")
    parser.add_argument("--composer-name", default="super-simplified-v2",
                        help="message_selection to choose from a setting list")
    parser.add_argument("--tool-variant", choices=tuple(TOOL_VARIANTS), default=DEFAULT_SAFETY_VARIANT)
    parser.add_argument("--tokenizer", required=True, help="Local model/tokenizer directory")
    parser.add_argument("--model-family", choices=("qwen3", "qwen3.5", "qwen3.8", "qwen4"), required=True)
    parser.add_argument("--tools-file", type=Path, help="Collector tools.jsonl for tools_id references")
    parser.add_argument("--chat-template-kwargs", type=json.loads, default={})
    parser.add_argument("--server-url", help="SGLang root URL; omit to only compile")
    parser.add_argument("--output", type=Path, help="Compiled JSON, or per-token annotation JSONL")
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.max_workers < 1 or args.max_tokens < 1 or args.batch_size < 1:
        parser.error("max-workers, batch-size and max-tokens must be positive")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tool_sets = None
    if args.tools_file:
        with args.tools_file.open() as source:
            tool_sets = {row["tools_id"]: row["tools"] for row in map(json.loads, source)}
    if args.dp_jsonl and not args.composer_setting:
        parser.error("--composer-setting is required with --dp-jsonl")
    if args.dp and args.dp_jsonl:
        parser.error("--dp and --dp-jsonl are mutually exclusive")
    setting = None
    if args.dp or args.dp_jsonl:
        setting = json.loads(args.composer_setting.read_text())
        if isinstance(setting, list):
            matches = [item for item in setting
                       if item.get("message_selection") == args.composer_name]
            if len(matches) != 1:
                parser.error(f"composer setting {args.composer_name!r} not found uniquely")
            setting = matches[0]
    if args.dp_jsonl:
        if not args.output:
            parser.error("--output is required with --dp-jsonl")
        compiled_output = args.output.with_suffix(".compiled.jsonl")
        failures = completed = 0
        with args.output.open("w") as output, compiled_output.open("w") as compiled_file:
            def compiled_forks():
                for line in args.trace.open():
                    if not line.strip():
                        continue
                    compiled = compile_dp(json.loads(line), tokenizer,
                                          model_family=args.model_family, setting=setting, tool_variant=args.tool_variant)
                    compiled_file.write(json.dumps(compiled.identity(), ensure_ascii=False) + "\n")
                    compiled_file.flush()
                    yield from compiled.forks(max_tokens=args.max_tokens,
                                              temperature=args.temperature)

            client_context = httpx.Client(
                trust_env=False, timeout=300,
                limits=httpx.Limits(max_connections=args.max_workers,
                                    max_keepalive_connections=args.max_workers),
            ) if args.server_url else nullcontext(None)
            with client_context as client:
                if args.server_url:
                    rows = _annotate_forks(
                        compiled_forks(), args.model_family, client, args.server_url,
                        max_workers=args.max_workers, batch_size=args.batch_size,
                        max_tokens=args.max_tokens, temperature=args.temperature,
                    )
                else:
                    rows = ()
                    for _ in compiled_forks():
                        pass
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    failures += row["status"] == "error"
                    completed += row["status"] == "completed"
        if args.server_url:
            print(json.dumps({"completed": completed, "failed": failures}), file=sys.stderr)
            if failures:
                raise SystemExit(1)
        return
    payload = json.loads(args.trace.read_text())
    if args.dp:
        compiled = compile_dp(payload, tokenizer, model_family=args.model_family, setting=setting, tool_variant=args.tool_variant)
    else:
        compiled = compile_trace(
            payload, tokenizer, model_family=args.model_family,
            tool_sets=tool_sets, chat_template_kwargs=args.chat_template_kwargs, tool_variant=args.tool_variant,
        )
    with args.output.open("w") if args.output else nullcontext(sys.stdout) as output:
        if not args.server_url:
            output.write(json.dumps(compiled.identity(), ensure_ascii=False) + "\n")
            return

        if args.output:
            args.output.with_suffix(".compiled.json").write_text(
                json.dumps(compiled.identity(), ensure_ascii=False) + "\n"
            )

        failures = completed = 0
        with httpx.Client(
            trust_env=False, timeout=300,
            limits=httpx.Limits(max_connections=args.max_workers, max_keepalive_connections=args.max_workers),
        ) as client:
            for row in annotate(
                compiled, client, args.server_url, max_workers=args.max_workers,
                batch_size=args.batch_size,
                max_tokens=args.max_tokens, temperature=args.temperature,
            ):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                failures += row["status"] == "error"
                completed += row["status"] == "completed"
        print(json.dumps({"trace_id": compiled.trace_id, "completed": completed, "failed": failures}), file=sys.stderr)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
