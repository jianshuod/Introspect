"""Streaming source readers; all augmentation outputs remain JSONL."""

import base64
import bz2
import json
from pathlib import Path
from typing import Any, Iterator, Sequence
from .references import ReferenceReader


def encode_extra(value):
    if isinstance(value, bytes):
        return {'base64': base64.b64encode(value).decode('ascii')}
    raise TypeError(f'cannot serialize {type(value).__name__}')


def json_array_rows(path: Path) -> Iterator[dict[str, Any]]:
    decoder = json.JSONDecoder()
    buffer = ""
    with path.open(encoding="utf-8") as handle:
        state = "open"
        while True:
            block = handle.read(1024 * 1024)
            buffer += block
            if state == "open":
                buffer = buffer.lstrip()
                if not buffer and block:
                    continue
                if not buffer.startswith("["):
                    raise ValueError(f"expected JSON array: {path}")
                buffer = buffer[1:]
                state = "first"
            while True:
                buffer = buffer.lstrip()
                if not buffer:
                    break
                if buffer.startswith("]"):
                    if state == "value":
                        raise ValueError(f"trailing JSON array comma: {path}")
                    if buffer[1:].strip():
                        raise ValueError(f"data after JSON array: {path}")
                    for tail in iter(lambda: handle.read(1024 * 1024), ""):
                        if tail.strip():
                            raise ValueError(f"data after JSON array: {path}")
                    return
                if state == "comma":
                    if not buffer.startswith(","):
                        raise ValueError(f"missing JSON array comma: {path}")
                    buffer = buffer[1:]
                    state = "value"
                    continue
                try:
                    row, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    break
                yield row
                buffer = buffer[end:]
                state = "comma"
            if not block:
                raise ValueError(f"incomplete JSON array: {path}")


def source_rows(path: Path, *, resolve_refs: bool = True) -> Iterator[tuple[int, dict[str, Any]]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        # AgentTrove's task_binary is an environment tarball, not model-visible text.
        columns = [name for name in parquet.schema_arrow.names if name != "task_binary"]
        index = 0
        for batch in parquet.iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                yield index, row
                index += 1
    elif path.name.endswith('.jsonl.bz2'):
        with bz2.open(path, 'rt', encoding='utf-8') as handle:
            for index, line in enumerate(handle):
                if line.strip():
                    yield index, json.loads(line)
    elif path.suffix == ".json":
        yield from enumerate(json_array_rows(path))
    else:
        with path.open(encoding="utf-8") as handle, ReferenceReader(path) as references:
            for index, line in enumerate(handle):
                if line.strip():
                    yield index, references.expand(json.loads(line)) if resolve_refs else json.loads(line)


def source_records(path):
    """Physical rows plus byte offsets; non-JSONL inputs have no row address."""
    if path.suffix == '.jsonl':
        offset = 0
        with path.open('rb') as stream:
            for index, line in enumerate(stream):
                start = offset
                offset += len(line)
                if line.strip():
                    yield index, json.loads(line), start
    else:
        for index, row in source_rows(path, resolve_refs=False):
            yield index, row, None


def shard_paths(inputs: Sequence[Path]) -> list[tuple[Path, Path]]:
    pairs = []
    destinations = set()
    for source in inputs:
        if source.is_file():
            files = [(source, Path(source.name))]
        elif source.is_dir():
            if (source / "grid_points").is_dir():
                files = [(path, path.relative_to(source)) for path in
                         sorted((source / "grid_points").glob("*/decision_points.jsonl"))]
            else:
                files = [(path, path.relative_to(source)) for path in sorted(source.rglob("*"))
                         if path.suffix in (".jsonl", ".parquet") and path.is_file()]
        else:
            raise FileNotFoundError(f"no such input: {source}")
        for path, relative in files:
            if path.suffix not in (".jsonl", ".json", ".parquet"):
                raise ValueError(f"unsupported trajectory shard: {path}")
            output = relative.with_suffix(".jsonl")
            if output in destinations:
                raise ValueError(f"duplicate output shard: {output}")
            destinations.add(output)
            pairs.append((path, output))
    if not pairs:
        raise FileNotFoundError(f"no trajectory shards under {[str(path) for path in inputs]}")
    return pairs

from collections.abc import Mapping

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

