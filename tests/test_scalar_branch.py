import base64
import json

import httpx
import torch
from torch.nn import functional as F

from src.introspect.activation_data import read_jsonl
from src.train.scalar_branch import epoch_batches, weighted_loss
from src.train.scalar_features import capture, prepare


def test_averaging_shared_prefix_targets_preserves_loss_and_gradient():
    logits = torch.tensor([-.7, 1.2], requires_grad=True)
    targets = torch.tensor([.1, .9, .3])
    expanded = logits[torch.tensor([0, 0, 1])]
    original = F.binary_cross_entropy_with_logits(expanded, targets, reduction='sum')
    aggregated = weighted_loss(logits, torch.tensor([.5, .3]), torch.tensor([2., 1.]))
    torch.testing.assert_close(original, aggregated)
    torch.testing.assert_close(torch.autograd.grad(original, logits)[0],
                               torch.autograd.grad(aggregated, logits)[0])


def test_length_batches_cover_every_branch_once_and_shuffle_deterministically():
    rows = [dict(input_ids=list(range(n))) for n in (2, 4, 3, 8, 9, 17, 64, 5, 32)]
    batches = epoch_batches(rows, 4, 17)
    assert sorted(i for batch in batches for i in batch) == list(range(len(rows)))
    assert all(1 <= len(batch) <= 4 for batch in batches)
    assert all(len({len(rows[i]['input_ids']).bit_length() for i in batch}) == 1 for batch in batches)
    assert batches == epoch_batches(rows, 4, 17)


def scalar_dataset(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps(dict(hidden_size=2, num_hidden_layers=64)))
    source = tmp_path / 'sparse'
    source.mkdir()
    (source / 'dataset.json').write_text(json.dumps(dict(model=str(model), hidden_size=2,
        positions=12, layers=[56, 64], site='block_output')))
    rows = []
    for i, split in enumerate(('train', 'validation', 'test')):
        for turn in range(2):
            rows.append(dict(trace_id=f'case-{i}:turn-{turn}', source='dataset',
                source_trace_id=f'case-{i}', split=split,
                input_ids=[1, 2, 3] if turn == 0 else [1, 2, 3, 4],
                positions=[1, 2] if turn == 0 else [1, 3],
                targets=[.1, .2] if turn == 0 else [.9, .8]))
    (source / 'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    output = tmp_path / 'dense'
    prepare(source, output, 8)
    return output, model


def test_full_context_and_original_continuous_targets_are_preserved(tmp_path):
    output, _ = scalar_dataset(tmp_path)
    rows = list(read_jsonl(output / 'branches.jsonl'))
    assert len(rows) == 3
    for row in rows:
        assert row['input_ids'] == [1, 2, 3, 4]
        assert row['positions'] == [1, 2, 3]
        assert row['targets'] == [.5, .2, .8]
        assert row['weights'] == [2, 1, 1]
        assert len(row['points']) == 4
        assert sorted(p['target'] for p in row['points']) == [.1, .2, .8, .9]
    assert json.loads((output / 'dataset.json').read_text())['boundary_layer'] == 56


def test_dense_capture_uses_one_complete_prefill(tmp_path, monkeypatch):
    output, model = scalar_dataset(tmp_path)
    calls = []

    def respond(request):
        if request.url.path == '/get_model_info':
            return httpx.Response(200, json=dict(model_path=str(model)))
        body = json.loads(request.content)
        ids = body['input_ids']
        assert body['feature_capture']['positions'] == {'mode': 'all'}
        positions = list(range(len(ids)))
        calls.append((ids, positions))
        assert body['sampling_params']['max_new_tokens'] == 0
        assert ids == [1, 2, 3, 4]
        values = torch.tensor([[ids[p], p] for p in positions], dtype=torch.bfloat16)
        record = dict(layer=56, schema_version='inscope.feature_capture.v1', site='block_output',
            positions=positions, shape=list(values.shape), encoding='base64', dtype='bfloat16',
            data=base64.b64encode(values.view(torch.uint8).numpy().tobytes()).decode())
        return httpx.Response(200, json=dict(meta_info=dict(features=[record], cached_tokens=positions[0])))

    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: original(**kw, transport=httpx.MockTransport(respond)))
    capture(output, 'http://test')
    assert len(calls) == 3
    row = next(read_jsonl(output / 'branches.jsonl'))
    saved = torch.load(output / 'boundaries' / row['shard'], weights_only=True)
    torch.testing.assert_close(saved['hidden'], torch.tensor([[1, 0], [2, 1], [3, 2], [4, 3]], dtype=torch.bfloat16))
    report = json.loads((output / 'capture-complete.json').read_text())
    assert report['computed_tokens'] == 12
