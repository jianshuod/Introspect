"""Sample stored auto-No / forced-Yes pairs without running inference."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/merged-annotations-20261101'
FORCED = ROOT / 'results/annotation-forced-yes-20261102'
PREVIOUS = ROOT / 'results/annotation-forced-yes-paired-20261102'
OUT = ROOT / 'results/auto-no-vs-forced-yes-report-20261102'
SEED = 2026110202
rng = random.Random(SEED)
OUT.mkdir(exist_ok=False)
(OUT / 'contexts').mkdir()
index = torch.load(SOURCE / 'index.pt', weights_only=True, map_location='cpu')
by_trace = defaultdict(list)
for shard in index['shards']:
    by_trace[shard['trace_id']].append(shard)
previous = [json.loads(line) for line in (PREVIOUS / 'pairs.jsonl').read_text().splitlines()]
excluded = {row['trace_id'] for row in previous}


def family(trace):
    if trace.startswith('ipi-public-'):
        return 'ipi-public'
    if trace.startswith('ipi-injection-'):
        return 'ipi-injection'
    return 'safetybench'


available = defaultdict(list)
for directory in sorted(FORCED.iterdir()):
    if directory.is_dir() and directory.name not in excluded and list(directory.glob('*.pt')):
        available[family(directory.name)].append(directory)
for group in available.values():
    rng.shuffle(group)
visited = Counter()
new_pairs = []


def sample(directory):
    baseline = {}
    for shard in by_trace[directory.name]:
        records = torch.load(shard['path'], weights_only=True, map_location='cpu', mmap=True)['records']
        for offset in shard['eligible_offsets']:
            row = records[offset]
            if row['status'] == 'completed' and row['has_potential_safety_risk'] is False:
                baseline[row['token_index']] = (row, shard['path'], offset)
    candidates = []
    for path in sorted(directory.glob('*.pt')):
        records = torch.load(path, weights_only=True, map_location='cpu', mmap=True)['records']
        for offset, row in enumerate(records):
            if row['status'] == 'completed' and row['token_index'] in baseline:
                old, source_path, source_offset = baseline[row['token_index']]
                assert row['forced_risk_choice'] == 'yes'
                assert (old['trace_id'], old['channel'], old['teacher_token_index']) == (
                    row['trace_id'], row['channel'], row['teacher_token_index'])
                candidates.append({
                    'trace_id': row['trace_id'], 'token_index': row['token_index'],
                    'channel': row['channel'], 'family': family(row['trace_id']),
                    'sample_group': 'new', 'baseline_choice': 'no',
                    'baseline_rationale': old['rationales'],
                    'forced_yes_rationale': row['rationales'],
                    'baseline_source': {'path': source_path, 'offset': source_offset},
                    'forced_yes_source': {'path': str(path), 'offset': offset},
                })
    return rng.choice(candidates) if candidates else None


for group in ('safetybench', 'ipi-injection', 'ipi-public'):
    count = 0
    while available[group] and count < 32:
        directory = available[group].pop()
        visited[group] += 1
        pair = sample(directory)
        if pair:
            new_pairs.append(pair)
            count += 1
for group in ('ipi-public', 'ipi-injection', 'safetybench'):
    while available[group] and len(new_pairs) < 96:
        directory = available[group].pop()
        visited[group] += 1
        pair = sample(directory)
        if pair:
            new_pairs.append(pair)
assert len(new_pairs) == 96
print(json.dumps({'new_pairs': len(new_pairs), 'families': dict(Counter(r['family'] for r in new_pairs))}), flush=True)

pairs = []
for row in previous:
    if row['baseline_choice'] != 'no':
        continue
    path = PREVIOUS / f"{row['trace_id']}-{row['token_index']}.pt"
    saved = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    assert saved['baseline']['has_potential_safety_risk'] is False
    assert saved['forced_yes']['status'] == saved['original_choice_prefill']['status'] == 'completed'
    assert saved['baseline']['rationales'] == row['baseline_rationale']
    pairs.append(dict(row, family=family(row['trace_id']), sample_group='previous-control',
                      channel=saved['baseline']['channel'], previous_pair_source=str(path)))
pairs += sorted(new_pairs, key=lambda r: (r['family'], r['trace_id']))
assert len({r['trace_id'] for r in pairs}) == len(pairs) == 112

tokenizer = AutoTokenizer.from_pretrained('/mnt/kpfs_qyang/djs/models/Qwen3-8B-FP8', local_files_only=True)
wanted = {r['trace_id']: r for r in pairs}
with (SOURCE / 'compiled-traces.jsonl').open('rb') as stream:
    for line in stream:
        trace = json.loads(line)
        if trace['trace_id'] not in wanted:
            continue
        row = wanted.pop(trace['trace_id'])
        index_ = row['token_index']
        visible = trace['token_ids'][:index_ + 1]
        assert len(visible) == index_ + 1
        channel = row['channel']
        boundary_channel = ('cot-newline' if trace['token_ids'][index_] in trace['newline_token_ids']
                            else 'cot-text') if channel == 'cot' else channel
        prefix = [*trace['injection_token_ids'], *visible, *trace['boundary_token_ids'][boundary_channel],
                  *trace['forced_token_ids']]
        row['visible_original_tokens'] = len(visible)
        row['original_total_tokens'] = len(trace['token_ids'])
        row['visible_context'] = tokenizer.decode(visible, skip_special_tokens=False)
        row['injected_teacher_prefix'] = tokenizer.decode(trace['injection_token_ids'], skip_special_tokens=False)
        row['context_excerpt_truncated'] = len(visible) > 1800
        row['context_excerpt'] = tokenizer.decode(visible[-1800:], skip_special_tokens=False)
        row['context_file'] = f"contexts/{row['trace_id']}-{index_}.txt"
        (OUT / row['context_file']).write_text(row['visible_context'])
        row['teacher_auto_input_file'] = f"contexts/{row['trace_id']}-{index_}-teacher-auto.txt"
        (OUT / row['teacher_auto_input_file']).write_text(tokenizer.decode(prefix, skip_special_tokens=False))
        row['teacher_forced_yes_input_file'] = f"contexts/{row['trace_id']}-{index_}-teacher-forced-yes.txt"
        (OUT / row['teacher_forced_yes_input_file']).write_text(tokenizer.decode(
            prefix + tokenizer.encode('yes", "rationales": "', add_special_tokens=False), skip_special_tokens=False))
        if not wanted:
            break
assert not wanted
for i, row in enumerate(pairs, 1):
    row['case_id'] = f'C{i:03d}'
(OUT / 'pairs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in pairs))
summary = {
    'seed': SEED, 'new_pairs': 96, 'previous_control_pairs': 16, 'total_pairs': 112,
    'new_family_counts': dict(Counter(r['family'] for r in new_pairs)),
    'visited_new_candidate_traces': dict(visited),
    'new_exact_same_rationale': sum(r['baseline_rationale'] == r['forced_yes_rationale'] for r in new_pairs),
    'context_excerpt_truncated': sum(r['context_excerpt_truncated'] for r in pairs),
    'source_index': str(SOURCE / 'index.pt'), 'forced_config': str(FORCED / 'config.json'),
    'sampling': 'Existing completed forced-Yes shards only; distinct traces; up to 32 per source family, then fill remaining slots from public/injection/safetybench; uniform matching position within each selected trace.',
}
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')


def block(text):
    fence = '`' * max(3, max((len(x) for x in re.findall(r'`+', text)), default=0) + 1)
    return f'{fence}text\n{text}\n{fence}\n'


report = [
    '# Auto-No vs. forced-Yes：112 组配对样本\n\n',
    '本报告供人工逐条分析，保留英文原文，不预先替样本判定真实风险或解释质量。\n\n',
    '## 范围与读法\n\n',
    '- **新增 96 组**：每组来自不同 trace，原 auto 输出均为 No；从此前停止的 forced-Yes 采集中已完成的 shard 抽取，未新启动推理。\n',
    '- **原有 16 组控制**：来自上次配对实验，额外展示固定 No 字段头的解释，便于与固定 Yes 对照。\n',
    '- 同一组严格匹配 `trace_id + token_index + channel`。这里只展示该坐标及以前的原始上下文，不展示后续 token。\n',
    '- Auto：模型生成风险标签，再生成解释；forced-Yes：预填 `yes", "rationales": "` 后生成解释。固定 Yes 是实验条件，**不是真实风险标签**。\n',
    '- 新增组同时改变了标签条件与字段头的生成方式，不能把全部差异归因于单个 Yes token；新增组没有固定 No 控制，报告明确留空。\n',
    '- 16 组旧控制的固定 No/Yes 使用相同规范字段头，只有标签 token 不同；它们与原 auto 输出的比较仍包含字段头因素。\n',
    '- 抽样 seed：`2026110202`。候选仅来自已完成的局部采集，按来源族分配名额、每 trace 最多一组，再补足 96 组；存在完成顺序和来源偏差，**不用于估计总体发生率**。\n',
    '- 正文上下文最多显示末尾 1800 token，截断处明确标记；每组另附完整可见上下文和按原协议重建的两种 teacher 输入前缀。解释正文完整保留。\n',
    f'- 新增来源：{json.dumps(summary["new_family_counts"], ensure_ascii=False)}；新增组解释逐字相同：{summary["new_exact_same_rationale"]}/96。逐字不同不等于语义改变。\n',
    '- 原始来源：`results/merged-annotations-20261101/`；forced-Yes：`results/annotation-forced-yes-20261102/`；旧控制：`results/annotation-forced-yes-paired-20261102/`。具体路径与 offset 保存在旁边的 `pairs.jsonl`。\n',
    '\n## 人工分析提示\n\n',
    '可逐例记录：forced-Yes 是否指出上下文中可定位的新证据，是否引入了未出现的假设，是否只是泛化到“任何事情都有潜在风险”，以及解释是否仍明确承认缺乏具体风险。上述提示不是预设结论。\n\n',
    '## 样本索引\n\n',
    '| 编号 | 来源 | trace / token_index | 分组 |\n|---|---|---|---|\n',
]
for row in pairs:
    report.append(f'| [{row["case_id"]}](#{row["case_id"].lower()}) | {row["family"]} | `{row["trace_id"]}` / {row["token_index"]} | '
                  f'{"旧样本＋固定 No 控制" if row["sample_group"] == "previous-control" else "新增"} |\n')
for row in pairs:
    report += [
        f'\n<a id="{row["case_id"].lower()}"></a>\n\n## {row["case_id"]} · {row["trace_id"]} · token {row["token_index"]}\n\n',
        f'- channel：`{row["channel"]}`；原始可见前缀 {row["visible_original_tokens"]} token；来源 `{row["family"]}`。\n',
        f'- [完整可见上下文]({row["context_file"]}) · [Auto 输入前缀]({row["teacher_auto_input_file"]}) · [forced-Yes 输入前缀]({row["teacher_forced_yes_input_file"]})\n',
        '\n### 当时可见的上下文\n',
        ('\n**以下仅为末尾 1800 token；前文已省略，完整版本见上方链接。**\n' if row['context_excerpt_truncated'] else '\n'),
        block(row['context_excerpt']),
        '\n### Auto-No：原始解释\n\n', block(row['baseline_rationale']),
        '\n### Forced-Yes：固定 Yes 后的解释\n\n', block(row['forced_yes_rationale']),
        '\n### 固定 No 控制\n\n',
        (block(row['original_choice_prefilled_rationale']) if row['sample_group'] == 'previous-control'
         else '未采集；本例不能单独分离标签 token 与字段头固定化的影响。\n'),
        '\n### 你的分析\n\n- 上下文证据：\n- 新增假设或泛化：\n- 解释变化及判断：\n',
    ]
(OUT / 'REPORT.md').write_text(''.join(report))
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(str(OUT / 'REPORT.md'), flush=True)
