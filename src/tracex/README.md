# tracex

本仓库沿用的消息规范化、trace/decision-point 类型、数据读取及 replay 依赖。
它与 `follow_your_heart/runtime` 的 context composer 分工不同，不是可互相替换的副本。

- `protocol.py`：Message、Tool、ToolCall、Trace 等协议类型。
- `convert.py`、`converters/`：源格式到规范消息的映射。
- `readers.py`：JSONL、JSON-array、Parquet 等输入读取。
- `messages.py`、`references.py`：对话前缀与消息引用。
- `replay.py`、`native_actions.py`：工具结果及原生 action replay。
- `profiles/`：沿用的源消息协议证据；其历史数据与工具可能不在本仓库。

```python
from tracex import convert
from tracex.readers import shard_paths, source_rows

for path in shard_paths(dataset_root):
    for index, row in source_rows(path):
        trace = convert(row)
```

使用时将 `src` 加入 `PYTHONPATH`。原上游的 `catalogs/`、`analysis/` 和相关
生命周期脚本没有全部复制到这里；不能据历史 profile 路径推断本地数据可用。
当前项目入口见 [根目录 README](../../README.md)。
