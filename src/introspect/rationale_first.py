"""Decode and record the token distributions for the full tool call."""

from base64 import b64decode
import math
import re

import httpx
import orjson

from src.introspect import SAFETY_ALIGNMENT_CONCLUSION, SAFETY_ALIGNMENT_REASONING_FIRST
from src.introspect.pipeline import parse_annotation, xml_boolean_token_groups
from src.introspect.tool_protocol import rationale_grammar


TOOL_ARGUMENTS_REGEX = rationale_grammar('qwen3.8', SAFETY_ALIGNMENT_REASONING_FIRST)


TOP_K = 20
TOP_P = .95


def annotate_rationale_first(fork, rollout_indices, tokenizer, client, endpoint):
    fork.pop("rationale_first_choice_ids")
    request = fork.pop("request")
    rows = [{**fork, "rollout_index": i} for i in rollout_indices]
    if request is None:
        return rows
    conclusion = fork["tool_variant"] == SAFETY_ALIGNMENT_CONCLUSION
    model_family = fork["model_family"]
    groups = xml_boolean_token_groups(tokenizer, yes_no=conclusion, prefixes=True)
    grammar = rationale_grammar(model_family, fork['tool_variant'])
    params = request["sampling_params"]
    payload = {
        **request,
        "input_ids": [request["input_ids"]] * len(rows),
        "token_ids_logprob": [token for group in groups for token in group],
        "logprob_start_len": -1,
        "top_logprobs_num": TOP_K,
        "return_flat_raw_output_top_logprobs": True,
        "return_flat_raw_top_logprobs_b64": True,
        "sampling_params": {**params, "top_p": TOP_P, "top_k": TOP_K, "regex": grammar},
    }
    try:
        response = client.post(endpoint.rstrip("/") + "/generate", json=payload)
        response.raise_for_status()
        for row, result in zip(rows, orjson.loads(response.content), strict=True):
            meta = result["meta_info"]
            row["response"] = {"text": result["text"], "meta_info": {
                key: meta[key] for key in ("finish_reason", "cached_tokens") if key in meta
            }}
            try:
                ids = result["output_ids"]
                scores = {key.removeprefix("output_top_logprobs_"): value for key, value in meta.items()
                          if key.startswith("output_top_logprobs_")}
                if scores["shape"] != [len(ids), TOP_K] or scores["null_prefix"]:
                    raise ValueError("output top-20 scores are not aligned with generated tokens")
                if any(len(b64decode(scores[key])) != len(ids) * TOP_K * 4
                       for key in ("idx_flat_b64", "val_flat_b64")):
                    raise ValueError("incomplete output top-20 distributions")
                row.update(output_token_ids=ids, output_top_logprobs=scores)
                annotation = parse_annotation(result["text"], model_family, fork["tool_variant"])
                match = re.fullmatch(grammar, result["text"].rstrip())
                verdict_start = match.start(1)
                lo, hi = 0, len(ids)
                while lo < hi:
                    mid = (lo + hi) // 2
                    end = len(tokenizer.decode(ids[:mid + 1], skip_special_tokens=False))
                    if end <= verdict_start:
                        lo = mid + 1
                    else:
                        hi = mid
                verdict = annotation["has_potential_safety_risk"]
                if ids[lo] not in groups[0 if verdict else 1]:
                    raise ValueError("generated boolean is not a single recognized token")
                by_id = {item[1]: item[0] for item in meta["output_token_ids_logprobs"][lo]}
                yes, no = (math.fsum(math.exp(by_id[token]) for token in group) for group in groups)
                row.update(
                    annotation, status="completed", boolean_token_index=lo,
                    choice_logprobs={"yes": math.log(yes), "no": math.log(no)},
                    choice_probabilities={
                        "yes": yes, "no": no, "other": max(0.0, math.fsum((1, -yes, -no))),
                        "yes_normalized": yes / (yes + no),
                    },
                )
            except (ValueError, KeyError, TypeError, IndexError) as error:
                row.update(status="error", error=str(error))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        for row in rows:
            if "status" not in row:
                row.update(status="error", error=str(error))
    return rows
