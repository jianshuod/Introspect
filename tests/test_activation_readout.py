import asyncio
import base64
import json
from collections import defaultdict

import httpx
import pytest
import torch
from torch.nn import functional as F

from src.introspect.activation_data import prepare, read_jsonl
from src.introspect.activation_readout import (
    capture, capture_groups, capture_identity, decode_features, fold_standardization, train,
)


def fixture_dataset(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({'hidden_size': 2, 'num_hidden_layers': 4}))
    source = tmp_path / 'annotations'
    source.mkdir()
    (source / 'config.json').write_text(json.dumps({'probability_temperature': 1}))
    positions, results, compiled = [], [], []
    for group in range(10):
        for turn in range(2):
            trace = f'case-{group}:turn-{turn}'
            ids = [1, group + 2, 20 + turn]
            for i in (1, 2):
                positions.append(dict(trace_id=trace, token_index=i, source='benchmark',
                                      source_trace_id=f'case-{group}', channel='assistant'))
                results.append(dict(trace_id=trace, token_index=i, condition='probability',
                    status='completed', boolean_probabilities=dict(yes_normalized=.1 if group < 5 else .9,
                                                                  yes_after_top_k_top_p=0)))
                results.append(dict(trace_id=trace, token_index=i, condition='forced-true', status='completed'))
            compiled.append(dict(trace_id=trace, token_ids=ids, tokenizer=str(model),
                injection_token_ids=[], token_coordinates='uninjected-token-sequence-v1'))
    (source / 'positions.json').write_text(json.dumps(positions))
    (source / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in results))
    compiled_path = tmp_path / 'compiled.jsonl'
    compiled_path.write_text(''.join(json.dumps(r) + '\n' for r in compiled))
    output = tmp_path / 'features'
    config = prepare(source, compiled_path, model, output, [2, 4])
    return output, config, compiled


def test_native_inputs_soft_labels_and_trajectory_splits(tmp_path):
    dataset, config, compiled = fixture_dataset(tmp_path)
    native = {r['trace_id']: r['token_ids'] for r in compiled}
    groups = defaultdict(set)
    for row in read_jsonl(dataset / 'requests.jsonl'):
        assert row['input_ids'] == native[row['trace_id']]
        assert row['positions'] == [1, 2]
        assert row['token_ids'] == row['input_ids'][1:]
        assert row['targets'] in ([.1, .1], [.9, .9])
        groups[row['source_trace_id']].add(row['split'])
    assert all(len(splits) == 1 for splits in groups.values())
    assert {next(iter(v)) for v in groups.values()} == {'train', 'validation', 'test'}
    assert config['positions'] == 40 and config['prefixes'] == 20 and config['trajectories'] == 10


def test_missing_probe_fails_instead_of_using_reasoning(tmp_path):
    dataset, config, _ = fixture_dataset(tmp_path)
    source = tmp_path / 'annotations'
    rows = list(read_jsonl(source / 'results.jsonl'))[1:]
    (source / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='cover exactly'):
        prepare(source, tmp_path / 'compiled.jsonl', tmp_path / 'model', tmp_path / 'new', [2])


def feature_record(layer, tensor, positions):
    return dict(schema_version='inscope.feature_capture.v1', layer=layer, site='block_output',
                positions=positions, shape=list(tensor.shape), dtype='bfloat16', encoding='base64',
                data=base64.b64encode(tensor.view(torch.uint8).numpy().tobytes()).decode())


def test_feature_decoding_requires_exact_coordinates():
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16)
    records = [feature_record(4, x, [2, 7])]
    torch.testing.assert_close(decode_features(records, [4], [2, 7], 2), x[None])
    with pytest.raises(ValueError, match='coordinates'):
        decode_features(records, [4], [7, 2], 2)
    with pytest.raises(ValueError, match='layer order'):
        decode_features(records, [3], [2, 7], 2)


def test_capture_reuses_only_exact_prefixes_within_same_trajectory():
    def row(ids, group='A'):
        return dict(source='dataset', source_trace_id=group, input_ids=ids)
    a, b, c, d = row([1, 2, 3]), row([1, 2]), row([1, 4]), row([1, 2], 'B')
    groups = capture_groups([b, c, d, a])
    assert groups == [[a, b], [c], [d]]


def test_standardization_folds_into_one_linear_projection():
    torch.manual_seed(1)
    x, w, b, mean, scale = (torch.randn(8, 3), torch.randn(1, 3), torch.randn(1),
                            torch.randn(3), torch.rand(3) + .1)
    folded_w, folded_b = fold_standardization(w, b, mean, scale)
    torch.testing.assert_close(F.linear(x, folded_w, folded_b), F.linear((x-mean)/scale, w, b))


def test_offline_training_selects_using_validation_and_exports_folded_head(tmp_path):
    dataset, config, _ = fixture_dataset(tmp_path)
    captures = dataset / 'hidden-states'
    captures.mkdir()
    for row in read_jsonl(dataset / 'requests.jsonl'):
        features = torch.tensor([[-2 if q < .5 else 2, 0] for q in row['targets']], dtype=torch.bfloat16)
        # Layer 2 carries signal; layer 4 is uninformative.
        torch.save(dict(**capture_identity(row, config), hidden=torch.stack([features, features * 0])),
                   captures / row['shard'])
    report = train(dataset, tmp_path / 'heads', epochs=30, batch_size=64, lr=.1)
    assert report['best_layer'] == 2
    assert report['test']['mae'] < report['constant_baseline_test']['mae']
    checkpoint = torch.load(tmp_path / 'heads/best.pt', weights_only=True)
    assert checkpoint['weight'].shape == (1, 2)
    assert 'mean' not in checkpoint and 'scale' not in checkpoint
    assert len(list(read_jsonl(tmp_path / 'heads/predictions.jsonl'))) == 40


def test_http_capture_native_request_and_resume(tmp_path, monkeypatch):
    dataset, config, _ = fixture_dataset(tmp_path)
    calls = []

    def respond(request):
        if request.url.path == '/get_model_info':
            return httpx.Response(200, json=dict(model_path=config['model']))
        body = json.loads(request.content)
        assert body['sampling_params']['max_new_tokens'] == 0
        assert body['input_ids'][0] == 1 and len(body['input_ids']) == 3
        positions = body['feature_capture']['positions']['index']
        calls.append(positions)
        x = torch.ones((len(positions), 2), dtype=torch.bfloat16)
        return httpx.Response(200, json=dict(output_ids=[], meta_info=dict(
            features=[feature_record(layer, x, positions) for layer in config['layers']])))

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: original(**kw, transport=httpx.MockTransport(respond)))
    asyncio.run(capture(dataset, ['http://test'], concurrency=2))
    assert len(calls) == 20
    asyncio.run(capture(dataset, ['http://test'], concurrency=2))
    assert len(calls) == 20
    assert json.loads((dataset / 'capture-complete.json').read_text())['positions'] == 40
