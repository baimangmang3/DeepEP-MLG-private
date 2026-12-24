"""CPU coverage of consecutive LL calls, plan changes and graph replay safety."""
from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe import api
from deep_ep_experimental.megamoe.mlg_inference import Layer, MlgInference


@pytest.mark.parametrize("separate,uses_ll", [(False, False), (False, True), (True, True)])
def test_consecutive_ll_staging(monkeypatch, separate, uses_ll):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("Requires E8M0 dtype")
    device = SimpleNamespace(capturing=False, stream=1)
    npu = SimpleNamespace(is_current_stream_capturing=lambda: device.capturing,
                          current_stream=lambda _: device.stream)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    group = SimpleNamespace(size=lambda: 8, rank=lambda: 2)
    data = torch.zeros(8, 7168, dtype=torch.uint8).view(torch.float8_e4m3fn)
    sf = torch.zeros(8, 224, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    buf = SimpleNamespace(x=data, x_sf=sf, _ll_inputs=(data, sf) if separate else None,
                          _ll_rows=8 if uses_ll else 0, uses_ll=uses_ll,
                          topk_idx=torch.empty(8, 8, dtype=torch.int32),
                          topk_weights=torch.empty(8, 8), prepare=lambda n: None, destroy=lambda: None)
    monkeypatch.setattr(api, "SymmBuffer", lambda *a, **kw: buf)
    session = MlgInference(group, "A8W4", capacity=8, preweight=True, auto_bs=True)
    layer = Layer("A8W4", (None, None), (None, None), session.layout, 2)

    def kernel(x, ids, gates, *a, **kw):
        assert ids[3:].flatten().tolist() == session._padding[offset:offset+8].tolist()
        assert torch.all(gates[3:] == 0)
        assert torch.all(x[0][3:].view(torch.uint8) == 0)
        assert torch.all(x[1][3:].view(torch.uint8) == 127)
        assert torch.all(gates[:3] == weight)
        kw["out"].zero_()

    monkeypatch.setattr(api, "_run", kernel)

    def buffered(y, w1, w2, b, *args, **kwargs):
        assert not separate and b is buf
        n = y.shape[0]
        kernel((b.x[:n], b.x_sf[:n]), b.topk_idx[:n], b.topk_weights[:n], out=y)

    monkeypatch.setattr(api, "fp8_fp4_mega_moe", buffered)
    ids = torch.arange(8, dtype=torch.int32).expand(3, -1)
    args = (data[:3].clone(), sf[:3].clone(), ids)

    def run(plan):
        nonlocal offset
        offset = plan.chunks[0][2]
        session.forward(layer, *args, torch.full((3, 8), weight), step=plan)

    offset, weight = 0, 1.0
    p = session.prepare(3, lengths=[3, 3, 3, 4]*2)
    run(p)
    before = buf.topk_idx._version
    weight = 2.0
    run(p)
    # Wave must rewrite both valid rows and the zero-gate tail.
    assert buf.topk_idx._version == before + (1 if uses_ll else 2)
    q = session.plan_step(3, lengths=[4, 4, 3, 4]*2)
    run(q)
    buf.topk_idx = torch.full_like(buf.topk_idx, -1)
    run(q)
    device.stream = 2
    buf.topk_idx.fill_(-1)
    run(q)
    session.prepare(3, lengths=[4, 4, 3, 4]*2)
    buf.topk_idx.fill_(-1)
    run(q)
    device.capturing = True
    buf.topk_idx.fill_(-1)
    run(q)
    device.capturing = False
    run(q)
    # Captured graph writes are invisible to Python state between eager calls.
    buf.topk_idx.fill_(-1)
    run(q)
    session.destroy()
    assert session._staged_tail is None
