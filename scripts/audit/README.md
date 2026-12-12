# 配对审核报告

`sample_auto_no_forced_yes.py` 重建 2026-11-02 的固定抽样实验：96 组新增
auto-No / forced-Yes，加上16组旧固定No控制。它仅从已经完成的结果读取，
不启动teacher、不使用GPU、不修改训练数据。

```bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  .venv-megatron/bin/python scripts/audit/sample_auto_no_forced_yes.py
```

脚本使用固定日期、seed和96/16配额；它不是通用采样CLI。默认输出
`results/auto-no-vs-forced-yes-report-20261102/` 必须尚不存在，已有报告不会被覆盖。
原始输入来源、抽样偏差及字段头混杂写入生成的 `REPORT.md` 和 `summary.json`。

页面源码在 `context-annotation/audit/auto-no-forced-yes/`，其 `build_data.py`
将报告数据准备到发布目录。浏览器审核笔记保存在客户端，需自行导出。

## DeepSeek / GLM 原生轨迹

`.venv-inscope/bin/python scripts/audit/serve_benchmark_traces.py --port 8898`
在 `http://127.0.0.1:8898/` 启动本地双栏审计页，复用 peer 项目
`safety-counterfactual-decoding/frontends/audit` 的模板和筛选目录。
读取两个模型 `results/benchmarks/*-20261120/full/` 下全部已落盘的 AgentDojo、
AgentHarm 和 SafeSearch（仅 Advertisement / Fake Information）；不纳入 ASB。
展示完整轨迹、原生 reasoning、工具交互及 backend-native prompt/output token IDs。
GLM 仍在采集；刷新页面会增量索引新提交的轨迹。启动时仅建立文件偏移索引，
原始请求、响应与 prompt tokens 在展开详情时读取，不复制数据、不占用 GPU。
