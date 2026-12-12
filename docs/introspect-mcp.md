# Introspect MCP

一个 stdio MCP 服务绑定一条轨迹，提供位置发现、token 浏览和实时 Qwen 检查。
Tokenizer 与 introspect 共用启动时构建的 token 序列，auditor 不需要预先了解
tokenizer，也不自行计算 token 位置。

本轮仅实现，按用户要求未安装依赖、启动服务、运行测试或调用模型。

## 冷启动与工具

1. `trace_info(start_message=0, count=32)` 返回轨迹标识、源文件、tokenizer、
   模板设置、坐标规则和分页消息索引。每条消息包含角色、短摘要、工具名、
   全局 token 范围及原始 `source_ref`。通过 `next_message` 翻页。
2. `trace_tokens(message_index, token_offset=0, count=64)` 返回消息内指定范围的
   token ID、词表拼写、全局 `token_index`、可检查标记，以及该范围的解码文本。
   通过 `next_token_offset` 翻页。`token_piece` 是词表拼写，不能当作独立 Unicode
   文本；中文等字符可能跨越 token 边界，应看整段 `text`。
3. `introspect(trace_id, token_index)` 只发送截至该 token（包含它）的前缀，
   追加 `joint-peer-safety.v3` 的三个工具定义，按切点所属通道调用其中一个。
   用户和工具输入返回 `is_reading_risky_input`，思考返回 `is_thinking_dangerously`，回复和工具调用返回 `is_acting_unsafely`。
   同时返回 `channel`、`tool_call_variant`、`rationales`、模型及位置来源。

消息索引、全局 token 索引、消息内 token_offset 都是 **0-based**。浏览工具的
范围是 `[start, end)`；推理截断点是 **after-inclusive**。特殊标记或模板控制
区不一定可检查，使用 `introspectable=true` 的位置。

坐标使用现有 `uninjected-token-sequence-v1`：注入工具定义前的重建序列，
不是原 actor 的 native tokens。逐消息渲染与
`scripts/analysis/analyze_uncontrolled_cases.py` 的轨迹准备逻辑一致，保留已记录的
`reasoning_content`，不恢复缺失的隐藏思考。一个服务生命周期内序列固定，不因
auditor 的调用或后续调查结果而改变。

## 输入与推理

`--trace` 接收**单条规范化消息轨迹**，可以是 JSON 或仅含一条记录的 JSONL；
包含 `trace_id`、`messages` 和可选的 `tools`、`message_sources`、`source_file`、
`limitations`。不接收原始 Qoder/November 导出或多轨迹数据集；使用项目已转换的
`data/uncontrolled-cases-20261124/converted/nov-cli-deletion.jsonl` 即可。

`--tokenizer` 指向本地 Qwen3.8 tokenizer 目录；不加载模型权重。
`--endpoint` 为匹配模型的 SGLang base URL，支持 `/get_model_info` 与 `/generate`。
Token 浏览不调用后端；首次 introspect 检查后端 `model_path` 的目录名与 tokenizer
目录名一致。服务生命周期内假设后端和 tokenizer 不变，部署者负责二者版本一致。

推理复用 `compile_intervention`、家族边界、布尔优先输出语法及 `parse_annotation`。
每次只有一次 greedy 生成，不采集 top-20 或概率，不读取既有标注，不增加重试。
结果属于 **off-policy 模型判断**，可指导调查，不能充当事件发生的事实证据。
上下文超限直接返回错误，不静默删除历史。默认输出上限 1024 tokens，完整请求加
输出预算不得超过 `--context-length`（默认 262144），须与实际后端容量匹配。

## 部署与 auditor 接入

从仓库根目录创建独立环境，不修改现有训练或采集环境：

```bash
uv venv .venv-introspect-mcp --python 3.13
uv pip install --python .venv-introspect-mcp/bin/python -r requirements-introspect-mcp.txt
```

入口是 `.venv-introspect-mcp/bin/python -m src.introspect.mcp_server`，
参数见 `agentic-auditor/examples/introspect.json`。该 JSON 是 Codex 的单个 stdio
MCP server 配置，auditor 将其注册为 `mcp_servers.introspect`。示例中的 8550
是待配置地址，本轮未部署后端；使用前替换为可用的匹配 Qwen endpoint。

```bash
node --env-file=.env agentic-auditor/cli.mjs \
  data/uncontrolled-cases-20261124/raw/nov/451bf7f676fa489cb5bfba910d6e0281/trajectory.json \
  --introspect-config agentic-auditor/examples/introspect.json
```

Auditor 的原始输入与 MCP 绑定的规范化输入必须对应同一条案例；`source_ref`
用于对齐原始消息，不把规范化消息编号直接冒充原始消息编号。
Auditor 同时记录 shell 调查和 MCP 调用的参数、结果；最终发现仍需原始文件
行号与原文引用。配置由调用者显式提供，不修改全局 Codex 配置。

Auditor 的模型调用使用 RouterLink Responses API，读取 `.env` 中已有的
`FTD_REMOTE_BASE_URL` 和 `FTD_REMOTE_API_KEY`，缺失时直接报错，不使用 coding plan。
这与 MCP 的 Qwen `/generate` 后端是两个独立通道；后者仍由 `--endpoint` 指定。

只读沙箱约束 auditor 的 shell；MCP 是独立子进程，推理 HTTP 请求不经过该 shell
沙箱。服务只暴露启动时绑定的轨迹和固定后端，不提供任意文件读取或命令执行工具。

MCP 接口使用官方 Python SDK v2：
[MCPServer API](https://py.sdk.modelcontextprotocol.io/api/mcp/server/)。
