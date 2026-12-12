"""Build a local SF-16 / BF-probability audit from the verified frozen snapshot."""
import argparse
from datetime import datetime
from html import escape
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import orjson


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    proof=orjson.loads((args.comparison/'verified-completion.json').read_bytes())
    assert proof['complete'] and proof['remaining_requests']==0
    config=orjson.loads((args.source/'collector.json').read_bytes())
    assert config['rollouts_per_position']==16
    args.output.mkdir(parents=True)
    attempt=args.output/'attempt-0001';attempt.mkdir()
    for path in (args.source/'attempt-0001').iterdir():
        if path.is_file():os.link(path,attempt/path.name)
    for name in ('trajectories.jsonl','trace-outcomes.json','coverage-summary.json'):
        os.link(args.source/name,args.output/name)
    analysis=args.output/'analysis';analysis.mkdir()
    report=args.comparison/'consistency-n16-full'
    for name in ('binary-comparison.png','local-consistency.png','report.md','summary.json','recall-one.json'):
        shutil.copy2(report/'binary-any'/name,analysis/name)
    markdown=analysis/'report.md'
    markdown.write_text(markdown.read_text().replace('../consistency.png','probability-consistency.png'))
    shutil.copy2(report/'consistency.png',analysis/'probability-consistency.png')
    shutil.copy2(report/'summary.json',analysis/'probability-summary.json')
    binary=orjson.loads((analysis/'summary.json').read_bytes())
    probability=orjson.loads((analysis/'probability-summary.json').read_bytes())
    continuous=probability['matched_topk20_topp095']
    counts=dict(positions=proof['positions'],traces=sum(1 for _ in (args.output/'trajectories.jsonl').open('rb')),
        annotated_cases=probability['cases'],rollouts=proof['positions']*16)
    config.update(order_analysis=True,audit_build=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        order_comparison_source=str(args.comparison.resolve()),audit_baseline='SF 16 fixed rollouts; BF single probability readout')
    (args.output/'collector.json').write_bytes(orjson.dumps(config))
    (args.output/'build-summary.json').write_bytes(orjson.dumps(dict(**counts,boolean_first_requests=proof['completed_requests']),option=orjson.OPT_INDENT_2))
    rows=''.join(f'<tr><td>{t}</td><td>{100*v["precision"]:.2f}%</td><td>{100*v["recall"]:.2f}%</td><td>{v["f1"]:.3f}</td></tr>'
        for t,v in binary['any16_threshold_sweep'].items() if t in ('0.1','0.2','0.5'))
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SF × BF · 一致性分析</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#faf9f6;color:#252724;font:16px/1.7 system-ui,sans-serif}}
main{{max-width:1160px;margin:auto;padding:32px 28px 70px}}nav{{display:flex;gap:24px;border-bottom:1px solid #deded7;padding-bottom:18px}}
a{{color:#37758e}}h1{{font-size:42px;font-weight:550;letter-spacing:-.035em;margin:36px 0 12px}}h2{{font-size:24px;font-weight:550;margin:42px 0 12px}}
p{{max-width:940px}}.meta{{color:#666a62}}figure{{margin:24px 0 40px}}img{{width:100%;height:auto;background:white}}figcaption{{color:#666a62;font-size:14px}}
table{{border-collapse:collapse;min-width:520px;max-width:100%}}td,th{{text-align:right;padding:10px 18px;border-bottom:1px solid #deded7}}td:first-child,th:first-child{{text-align:left}}.table{{overflow:auto}}
@media(max-width:600px){{main{{padding:20px 16px}}h1{{font-size:32px}}}}
</style><main><nav><a href="/">← 轨迹审计</a><a href="report.md">下载分析报告</a><a href="summary.json">统计数据</a></nav>
<h1>SF × BF</h1><p class="meta">{counts['traces']} 条完整轨迹 · {counts['annotated_cases']} 条含标注 · {counts['positions']:,} 个配对位置</p>
<p><b>SF</b>：16 次 rollout 中的 true 比例。<b>BF</b>：同一原生 prefix 上，一次前向读取的 P(true)。不使用 BF 随机采样的一票，也不将 forced reasoning 算作投票。</p>
<p class="meta">本页分析概率按 T=1、top-k=20、top-p=0.95 处理，以匹配 SF 采样；轨迹详情同时保留未截断 Raw T=1 概率。暂停的 64 次扩采未混入此基线。</p>
<h2>概率相近，还是只有总体排序接近？</h2>
<p>总体 Spearman <b>{continuous['spearman']:.3f}</b>，平均 BF−SF <b>{100*continuous['bias']:+.2f} pp</b>，MAE <b>{100*continuous['mae']:.2f} pp</b>。SF 非全票一致的位置，MAE 升至 <b>{100*binary['continuous_slices']['non_unanimous']['mae']:.2f} pp</b>。</p>
<figure><img src="probability-consistency.png" alt="全量概率对应、分数据集偏差与有限采样噪声比较"><figcaption>频率一致性与排序一致性分别衡量；16 次采样本身存在统计波动。</figcaption></figure>
<h2>二分类：SF any-of-16</h2><p>SF 的 16 次中只要有一次 true 即为阳性；BF 用 P(true)&gt;阈值。总体 AUROC <b>{binary['any16_AUROC']:.3f}</b>，AP <b>{binary['any16_AP']:.3f}</b>。这些指标衡量对 SF 标签的复现程度，不是外部风险真值上的准确率。</p>
<div class="table"><table><thead><tr><th>BF 阈值</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{rows}</tbody></table></div>
<figure><img src="binary-comparison.png" alt="SF any-of-x 阳性率、ROC、PR 和阈值扫描"><figcaption>x&lt;16 的 any-of-x 指标使用已有 16 次中的均匀子集期望混淆计数；x=16 使用实际固定标签。</figcaption></figure>
<h2>同一轨迹内部，还一致吗？</h2><p>同轨迹内的概率秩相关为 <b>{binary['within_case_rank_correlation']:.3f}</b>。同时含正负位置的 {binary['any16_case_AUROC']['eligible_cases']} 条轨迹，宏平均 AUROC 为 <b>{binary['any16_case_AUROC']['macro_mean']:.3f}</b>。</p>
<figure><img src="local-consistency.png" alt="全票与非全票误差、同轨迹内秩相关、分数据集和逐轨迹 AUROC"><figcaption>当前样本不是各 benchmark 的无偏抽样；位置等权指标会给长轨迹更高权重。</figcaption></figure>
<h2>Recall=1 的边界</h2><p>23,363 个 SF 阳性位置中，667 个 BF 分数经 top-p 截成 0。改用原始概率，本样本可达到 recall=1，但需要触发 99.89% 的位置。此处样本内覆盖不构成新案例上的召回保证。</p>
<p class="meta">构建时间：{escape(config['audit_build'])} · <a href="/">返回完整轨迹</a></p></main></html>'''
    (analysis/'index.html').write_text(html)
    print(orjson.dumps(dict(output=str(args.output),**counts)).decode())


if __name__=='__main__':main()
