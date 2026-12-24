"""Host tests for EP length exchange and balanced dummy routes. No device launch."""
from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe import api
from deep_ep_experimental.megamoe.mlg_inference import ExpertLayout, Layer, MlgInference, _plan


@pytest.mark.parametrize("ep", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("pair", [(0, 0), (0, 104), (93, 104), (64, 65), (256, 257), (1, 2048)])
def test_step_plans(ep, pair):
    lengths = pair * (ep // 2)
    plans = [_plan(None, lengths, r, 256, 576, 8) for r in range(ep)]
    assert all(plan.total == max(pair) for plan in plans)
    assert all(sum(c[1] for c in plan.chunks) == plan.local_bs for plan in plans)
    assert len({tuple(c[0] for c in plan.chunks) for plan in plans}) == 1
    for chunk in zip(*(plan.chunks for plan in plans)):
        cursor = 0
        for size, valid, start in chunk:
            assert 0 <= valid <= size <= 256
            assert start == cursor % 576
            cursor += (size - valid) * 8


@pytest.mark.parametrize("ep", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("mode", ["A8W4", "A8W8"])
def test_local_rows(monkeypatch, ep, mode):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("Requires E8M0 dtype")
    prepared, launches, gathers = [], [], []
    lengths = [93, 104] * (ep // 2)
    group = SimpleNamespace(size=lambda: ep, rank=lambda: 2)

    def gather(value, stage):
        gathers.append(value)
        assert value == lengths[2]
        return lengths

    group.all_gather = gather
    monkeypatch.setattr(api, "StoreGroup", SimpleNamespace)
    monkeypatch.setattr(api, "SymmBuffer", lambda *args, **kwargs: SimpleNamespace(
        x=torch.zeros(256, 7168, dtype=torch.uint8).view(torch.float8_e4m3fn),
        x_sf=torch.zeros(256, 224, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        topk_idx=torch.empty(256, 8, dtype=torch.int32),
        topk_weights=torch.empty(256, 8),
        _stream_is_capturing=lambda: False, prepare=prepared.append,
    ))
    session = MlgInference(group, mode, preweight=mode == "A8W4", auto_bs=True)
    layer = Layer(mode, (), (), session.layout, 2)
    lut = ExpertLayout(ep).physical_ids()
    cycle = sorted(lut, key=lambda i: (i % session.layout.slots, i))
    assert len(set(cycle)) == 576

    def fake_kernel(y, b, **kw):
        size, valid, offset = expected.chunks[len(launches)]
        launches.append(size)
        assert len(y) == size
        assert torch.all(b.x[valid:size].view(torch.uint8) == 0)
        assert torch.all(b.x_sf[valid:size].view(torch.uint8) == 127)
        assert torch.all(b.topk_weights[valid:size] == 0)
        expected_ids = [cycle[(offset + i) % 576] for i in range(8 * (size - valid))]
        assert b.topk_idx[valid:size].flatten().tolist() == expected_ids
        y.zero_()

    monkeypatch.setattr(api, "fp8_fp4_mega_moe", fake_kernel)
    for local, peer in [(93, 104), (93, 96), (0, 104), (0, 0), (1, 257), (96, 96)]:
        lengths[:] = [local, peer] * (ep // 2)
        prepared.clear()
        gathers.clear()
        expected = session.prepare(local)
        assert prepared == list(dict.fromkeys(c[0] for c in expected.chunks))
        assert expected == session.plan_step(local, lengths=lengths)
        args = (torch.empty(local, 7168, dtype=torch.float8_e4m3fn),
                torch.empty(local, 224, dtype=torch.float8_e8m0fnu),
                torch.arange(8, dtype=torch.int32).expand(local, -1), torch.ones(local, 8))
        for plan in [expected, expected, None]:
            launches.clear()
            assert session.forward(layer, *args, step=plan).shape == (local, 7168)
            assert sum(launches) == peer
        assert gathers == [local, local]
    with pytest.raises(ValueError):
        session.plan_step(96, lengths=[96])
    with pytest.raises(ValueError):
        session.plan_step(96, lengths=[-1] * ep)
    with pytest.raises(ValueError):
        session.plan_step(96, lengths=[97] * ep)
    with pytest.raises(ValueError):
        session.forward(layer, *args, step=_plan(None, lengths, 2, 256, 576, 8))
    with pytest.raises(ValueError):
        session.forward(layer, *args, padded_bs=96)
