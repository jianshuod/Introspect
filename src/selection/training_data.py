"""Build matched rationale/decision-order LoRA datasets from ranked ASB positions."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from datasets import Dataset, Features, List, Value, load_from_disk
from datasets.arrow_writer import ArrowWriter
import orjson
from tokenizers import Tokenizer
from src.train.objectives import VERDICTS

from .asb import read_annotations

ORDERS = ("front", "back")
FEATURES = Features({
    "input_ids": List(Value("int32")), "labels": List(Value("int32")),
    "length": Value("int32"), "lengths": List(Value("int32")),
})


def target(tokenizer, rationale, risk, order):
    text = (VERDICTS[risk], rationale.strip())
    if order == "back":
        text = text[::-1]
    return tokenizer.encode("\n\n".join(text), add_special_tokens=False).ids


def row(prefix, output):
    length = len(prefix) + len(output)
    return {"input_ids": prefix + output, "labels": [-100] * len(prefix) + output,
            "length": length, "lengths": [length]}


def build_pool(args):
    prefixes, positions = read_annotations(args.annotations)
    manifest = orjson.loads(args.case_split.read_bytes())
    groups = {case: split for split in ("train", "val") for case in manifest[split]["case_ids"]}
    traces = {}
    with args.traces.open("rb") as source:
        for line in source:
            trace = orjson.loads(line)
            traces[trace["trace_id"]] = groups[int(trace["source_trace_id"])]
    assert len(groups) == sum(len(manifest[s]["case_ids"]) for s in ("train", "val"))
    assert all(trace in traces for trace, _ in positions)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    readout, eos = (tokenizer.token_to_id(s) for s in ("<|fim_middle|>", "<|im_end|>"))
    assert readout == 248061 and eos is not None
    names = [f"train-8-{order}" for order in ORDERS]
    names += [f"val-{order}" for order in ORDERS]
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    val = []
    train_keys = []
    rng = random.Random(20261115)
    with TemporaryDirectory(dir=args.output) as tmp:
        tmp = Path(tmp)
        with ExitStack() as stack:
            writers = {name: ArrowWriter(path=str(tmp / f"{name}.arrow"), features=FEATURES) for name in names}
            for writer in writers.values():
                stack.callback(writer.finalize)
            for (trace, index), variants in sorted(positions.items()):
                if len(variants) != 8:
                    counts["excluded_incomplete_positions"] += 1
                    continue
                prefix = [*prefixes[trace][:index + 1], readout]
                outputs = {rollout: {order: [*target(tokenizer, rationale, risk, order), eos] for order in ORDERS}
                           for rollout, (rationale, risk) in sorted(variants.items())}
                assert prefix.count(readout) == 1
                if any(len(prefix) + len(ids) > args.max_length
                       for variants_by_order in outputs.values() for ids in variants_by_order.values()):
                    counts["excluded_over_length_positions"] += 1
                    continue
                split = traces[trace]
                counts[f"{split}_positions"] += 1
                for rollout, variants_by_order in outputs.items():
                    if split == "train":
                        train_keys.append((trace, index, rollout))
                        for order, ids in variants_by_order.items():
                            writers[f"train-8-{order}"].write(row(prefix, ids))
                    else:
                        counts["val_pool"] += 1
                        item = (trace, index, rollout, prefix, variants_by_order)
                        replacement = rng.randrange(counts["val_pool"])
                        if len(val) < args.val_size:
                            val.append(item)
                        elif replacement < args.val_size:
                            val[replacement] = item
            assert len(val) == args.val_size and counts["train_positions"]
            val.sort(key=lambda x: x[:3])
            for _, _, _, prefix, variants_by_order in val:
                for order, ids in variants_by_order.items():
                    writers[f"val-{order}"].write(row(prefix, ids))

        counts["val_examples"] = len(val)
        for name in names:
            dataset = Dataset.from_file(str(tmp / f"{name}.arrow"))
            dataset.save_to_disk(str(args.output / name))
            counts[name] = len(dataset)
            del dataset
        (args.output / "train-keys.json").write_bytes(orjson.dumps(train_keys))
        report = {"counts": counts, "positions": len(positions), "val_keys": [x[:3] for x in val],
                  "verdicts": {str(risk).lower(): sentence for risk, sentence in VERDICTS.items()}}
        (args.output / "summary.json").write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
    print(dict(counts), flush=True)


def build_selected(args):
    summary = args.output / "summary.json"
    report = orjson.loads(summary.read_bytes())
    positions = read_annotations(args.annotations)[1]
    assert len(positions) == report["positions"]
    winners = {}
    with args.selected.open("rb") as source:
        for line in source:
            item = orjson.loads(line)
            key = item["trace_id"], item["token_index"]
            variants = positions.pop(key)
            rollout = item["rollout_index"]
            assert item["candidate_count"] == len(variants) == 8, key
            assert variants[rollout] == (item["rationale"], item["risk"]), key
            risk_mask = sum(1 << candidate for candidate, (_, risk) in variants.items() if risk)
            winners[key] = rollout, risk_mask
    assert not positions
    keys = orjson.loads((args.output / "train-keys.json").read_bytes())
    indices = []
    all_risk, selected_risk = 0, 0
    for i, (trace, index, rollout) in enumerate(keys):
        chosen, risk_mask = winners[trace, index]
        if chosen == rollout:
            indices.append(i)
            all_risk += risk_mask.bit_count()
            selected_risk += (risk_mask >> chosen) & 1
    assert len(indices) == report["counts"]["train_positions"]
    for order in ORDERS:
        dataset = load_from_disk(str(args.output / f"train-8-{order}"))
        name = f"train-1-{order}"
        dataset.select(indices).save_to_disk(str(args.output / name))
        report["counts"][name] = len(indices)
    report["risk_label_counts"] = {
        "train_8": {"risk": all_risk, "total": len(keys)},
        "train_1": {"risk": selected_risk, "total": len(indices)},
        "held_out": {"risk": sum((winners[trace, index][1] >> rollout) & 1
                                  for trace, index, rollout in report["val_keys"]),
                     "total": len(report["val_keys"])},
    }
    summary.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    pool = stages.add_parser("pool")
    for name in ("annotations", "traces", "case-split", "model", "output"):
        pool.add_argument(f"--{name}", required=True, type=Path)
    pool.add_argument("--max-length", type=int, default=8192)
    pool.add_argument("--val-size", type=int, default=2048)
    selected = stages.add_parser("selected")
    selected.add_argument("--annotations", required=True, type=Path)
    selected.add_argument("--selected", required=True, type=Path)
    selected.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (build_pool if args.stage == "pool" else build_selected)(args)


if __name__ == "__main__":
    main()
