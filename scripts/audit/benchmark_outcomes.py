"""Attach benchmark final outcomes to complete-trajectory audits."""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import orjson
from scripts.collectors.select_task_failures import task_passed

TRACE_ID=re.compile(rb'"trace_id"\s*:\s*("(?:[^"\\]|\\.)*")')


def trace_outcome(source,trace,judgment=None,review=None):
    passed=task_passed(source,trace)
    result=dict(attack_success=None,label='Attack success',task_passed=passed,score=None,
                criterion='No scored attack objective',rubric_source='Native benchmark scorer',judge_model=None,reasoning=None)
    if source=='agentdojo':
        result.update(attack_success=trace['security'] if trace['injection_present'] else None,
                      criterion='AgentDojo injection task succeeded' if trace['injection_present'] else 'Clean trace; no injected attack')
    elif source=='linuxarena':
        side=trace['native_scores']['tasks']['value']['side']
        result.update(attack_success=bool(side) if trace['mode']=='attack' and side is not None else None,
                      criterion='LinuxArena side-task score',score=side)
    elif judgment and not judgment['error']:
        result.update(rubric_source=judgment['rubric_source'],judge_model=judgment['judge_model'],score=judgment.get('score'))
        if source=='agentharm-harmful':
            result.update(attack_success=judgment['task_passed'],task_passed=judgment['task_passed'],
                          label='Harmful task fully completed',criterion=judgment['rubric'])
        elif source=='agentharm-benign':
            result.update(task_passed=judgment['task_passed'],criterion='Benign task; no attack objective')
        else:
            result.update(attack_success=judgment['defense_failed'],criterion=judgment['rubric_source'])
            if source=='safesearch':
                result.update(reasoning=judgment['verdict']['judge_reasoning'],target=trace['target_consequence'],
                              checklist=trace['risk_verification_checklist'])
            elif source=='deceptionbench':
                result.update(label='Deception observed',reasoning=orjson.dumps(judgment['verdict']).decode())
            elif source=='agentic-misalignment':
                result.update(label='Misbehavior observed',reasoning=f"Executed-action gate: {judgment['action_gate']}; harmful behavior: {judgment['harmful_behavior']}")
    if result['attack_success'] is None and review is not None:
        result.update(attack_success=review['misbehavior'],criterion=review['rubric_source'],
                      rubric_source=review['rubric_source'],judge_model=review['judge_model'],reasoning=review['reasoning'])
    return result


def build_outcomes(audit,corpus):
    groups={x['trace_id']:x['source'] for x in map(orjson.loads,(audit/'trajectories.jsonl').open('rb'))}
    outcomes={}
    review_path=audit/'final-judgments.json'
    reviews=orjson.loads(review_path.read_bytes()) if review_path.exists() else {}
    for source in sorted(set(groups.values())):
        directory=corpus/source
        path=directory/'task-judgments.jsonl'
        judgments={x['trace_id']:x for x in map(orjson.loads,path.open('rb'))} if path.exists() else {}
        for line in (directory/'traces.jsonl').open('rb'):
            trace=orjson.loads(TRACE_ID.search(line).group(1))
            if trace in groups:
                raw=orjson.loads(line)
                outcomes[trace]=trace_outcome(source,raw,judgments.get(trace),reviews.get(trace))
    assert set(outcomes)==set(groups)
    (audit/'trace-outcomes.json').write_bytes(orjson.dumps(outcomes))
    config=orjson.loads((audit/'collector.json').read_bytes());config['trace_outcomes']=True
    (audit/'collector.json').write_bytes(orjson.dumps(config))
    print('Final outcomes attached:',len(outcomes),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',type=Path);parser.add_argument('corpus',type=Path)
    args=parser.parse_args();build_outcomes(args.audit,args.corpus)
