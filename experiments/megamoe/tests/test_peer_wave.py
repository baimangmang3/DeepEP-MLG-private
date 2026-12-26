"""Public LL contracts that can be checked without starting a device runtime."""

import sys
from types import SimpleNamespace

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend, ll_weights


def test_reject_native_wheel_without_a4_postweight_sizing(monkeypatch):
    monkeypatch.setattr(api, "require_native", lambda _: SimpleNamespace(create_megamoe_runtime=True))
    monkeypatch.setitem(sys.modules, api.__package__ + "._C", SimpleNamespace(api_protocol=15))
    with pytest.raises(RuntimeError, match="versions differ"):
        api._extension.__wrapped__()


@pytest.fixture
def peer(monkeypatch):
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: True))
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    return dict(
        world=64,
        ranks_per_node=8,
        experts=384,
        shared=1,
        hidden=5120,
        intermediate=2304,
        topk=6,
        capacity=1024,
        mma_type="fp8xfp4",
        preweighted=True,
        variable=False,
        need_grad=False,
    )


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
def test_peer_wave(peer, experts, mma):
    peer.update(experts=experts, mma_type=mma)
    assert backend.ll_eligible(**peer)
    assert backend.mte_config_supported(64, experts, 1024, 6, 5120, 2304, mma, 1)


@pytest.mark.parametrize(
    "override",
    [
        {"world": 1},
        {"world": 12},
        {"world": 128},
        {"world": 4, "ranks_per_node": 4, "experts": 516},
        {"ranks_per_node": 4},
        {"capacity": 1025},
        {"capacity": 0},
        {"experts": 0},
        {"experts": 383},
        {"experts": 1088},
        {"shared": 2},
        {"hidden": 512},
        {"hidden": 1280},
        {"hidden": 8704},
        {"intermediate": 0},
        {"intermediate": 320},
        {"intermediate": 4352},
        {"topk": 0},
        {"topk": 17},
        {"hidden": 8192, "topk": 13, "shared": 1},
        {"mma_type": "fp8xfp8"},
        {"preweighted": False},
        {"variable": True},
        {"need_grad": True},
    ],
)
def test_non_peer_layouts_do_not_reserve_queues(peer, override):
    assert not backend.ll_eligible(**{**peer, **override})


@pytest.mark.parametrize(
    "ep,experts,h,inner,k,shared",
    [
        (4, 8, 1024, 256, 2, 0),
        (8, 128, 6144, 3072, 4, 1),
        (16, 512, 2560, 640, 10, 0),
        (32, 288, 4096, 2048, 8, 1),
        (64, 256, 6144, 2048, 8, 1),
        (64, 896, 3584, 3072, 16, 0),
        (64, 512, 1536, 1536, 16, 1),
        (128, 384, 7168, 3072, 6, 0),
    ],
)
def test_a4_mte_layout_is_independent_of_ll(ep, experts, h, inner, k, shared):
    assert backend.mte_config_supported(ep, experts, 1024, k, h, inner, "fp4xfp4", shared)
    assert not backend.mte_config_supported(ep, experts, 1024, 33, h, inner, "fp4xfp4", shared)
    assert not backend.mte_config_supported(ep, experts, 1024, k, h + 64, inner, "fp4xfp4", shared)


def test_dedicated_queue_required(peer, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    assert not backend.ll_eligible(**peer)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    assert not backend.ll_eligible(**peer)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize(
    "h,inner,k,experts,shared",
    [
        (2560, 640, 10, 512, 1),
        (1536, 1536, 16, 512, 1),
        (3072, 1536, 8, 256, 0),
        (4096, 1536, 8, 128, 0),
        (6144, 2048, 8, 256, 1),
        (3584, 3072, 16, 896, 0),
        (1024, 256, 1, 64, 0),
        (8192, 4096, 12, 1024, 1),  # 208 KiB, including the shared row
        (8192, 4096, 13, 1024, 0),
    ],
)
def test_extended_shapes_support_registered_ll(peer, mma, h, inner, k, experts, shared):
    assert backend.ll_eligible(64, 8, experts, shared, h, inner, k, 1, mma, True)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize(
    "world,experts,h,inner,k,shared",
    [
        (4, 448, 5120, 2304, 6, 1),
        (8, 8, 1024, 256, 2, 0),
        (16, 512, 2560, 640, 10, 1),
        (24, 384, 5120, 2304, 6, 1),
        (32, 288, 4096, 2048, 8, 1),
        (32, 352, 4096, 1536, 8, 1),
        (64, 384, 5120, 2304, 6, 1),
        (64, 448, 5120, 2304, 6, 1),
        (64, 256, 6144, 2048, 8, 1),
        (64, 512, 8192, 2048, 10, 1),
        (64, 256, 2048, 512, 8, 1),
        (64, 128, 6144, 3072, 4, 1),
        (64, 896, 3584, 3072, 16, 0),  # routed projection only
        (64, 512, 1536, 1536, 16, 1),
        (64, 384, 7168, 3072, 6, 0),
        (64, 384, 7168, 3072, 6, 1),
        (8, 576, 7168, 3072, 8, 1),
        (16, 576, 7168, 3072, 8, 1),
        (32, 576, 7168, 3072, 8, 1),
        (64, 576, 7168, 3072, 8, 1),
    ],
)
def test_ll_window_geometry(peer, backend, monkeypatch, mma, world, experts, h, inner, k, shared):
    # Exercise the public constructor, including the native registration ABI.
    dist, ext = backend.dist, backend.ext
    ext.ll_device_supported = lambda: True
    pg = dist.ProcessGroup()
    pg.size, pg.rank = lambda: world, lambda: 0
    pg._get_backend = lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: "ep64")
    dist.get_world_size = lambda group: group.size()
    dist.is_initialized = lambda: world > 8
    dist.get_backend = lambda group: "hccl"
    dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value] * len(rows))
    backend.buffer._runtime.stream.synchronize = lambda: None
    ext.buffer_size = lambda *args, **kwargs: 2 << 20
    packed = mma == "fp4xfp4"
    calls = []

    def window(*args):
        calls.append(args)
        return SimpleNamespace(
            channels=42 if world > 8 else 1, target=lambda: b"1" if world > 8 else b"", post=lambda *args: None, finish=lambda: None,
            input=lambda data, scale: data, close=lambda: None,
        )

    ext._WaveWindow = window
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    soft = experts == 576 and not packed
    buf = api.SymmBuffer(
        pg, experts, 32, k, h, inner, shared, mma, ranks_per_node=min(8, world), route_weight_before_quant=True,
        activation="swiglu_soft_clamp" if soft else "swiglu",
    )
    try:
        assert buf._mlg_soft_ll is soft
        assert calls == [(4096, 2 << 20, packed, "ep64" if world > 8 else "", h, k)]
        assert buf._session_backend == "mte" and buf.uses_ll and buf._ll_channels == (42 if world > 8 else 1)
        assert buf.topk_idx.shape == (32, k)
        assert (buf.x_fp4_sf if packed else buf.x_sf).shape == (32, h // 32)
    finally:
        buf.destroy()


@pytest.mark.parametrize("other_rank", [True, False])
def test_ll_forward_agreement_is_collective_and_cached(backend, other_rank, monkeypatch):
    buf = backend.buffer
    buf._fallback_bytes = 2 << 20
    probes = []
    panels = object()
    monkeypatch.setattr(ll_weights, "streams", lambda *args: panels)

    def gather(rows, value, **kwargs):
        probes.append(value)
        rows[:] = [value, (other_rank, None)]

    backend.dist.all_gather_object = gather
    expected = panels if other_rank else None
    assert buf._ll_streams(True, (), (), False, False) is expected
    assert buf._ll_streams(True, (), (), False, True) is expected
    if other_rank:
        with pytest.raises(ValueError, match="prepare collectively"):
            buf._ll_streams(False, (), (), False, False)
    else:
        assert buf._ll_streams(False, (), (), False, False) is None
    assert probes == [(True, None)]


@pytest.mark.parametrize("automatic", [True, False])
def test_ll_conversion_failure_precedes_collective_selection(backend, automatic, monkeypatch):
    buf = backend.buffer
    buf._fallback_bytes = (2 << 20) if automatic else 0

    def unavailable(*args):
        raise ValueError("unrepresentable exponent")

    monkeypatch.setattr(ll_weights, "streams", unavailable)
    backend.dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value, (True, None)])
    if automatic:
        assert buf._ll_streams(True, (), (), False, False) is None
        assert buf._agreed_ll is False
    else:
        with pytest.raises(ValueError, match="rank=0: .*unrepresentable exponent"):
            buf._ll_streams(True, (), (), False, False)
        assert buf._agreed_ll is None


@pytest.mark.parametrize("mma,shared", [("fp8xfp4", 2), ("fp4xfp4", 1)])
@pytest.mark.parametrize("pre", [False, True])
def test_w4_mte_weight_placement_without_registered_window(backend, mma, shared, pre):
    backend.ext.ll_device_supported = lambda: False
    calls = []

    def size(*args, **kwargs):
        calls.append((args[5], kwargs))
        return 2 << 20

    backend.ext.buffer_size = size
    backend.ext.Plan = lambda *args, **kwargs: SimpleNamespace(pre=args[13], **kwargs)
    buf = api.SymmBuffer(
        backend.buffer.group, 128, 32, 16, 3584, 3072, shared, mma, ranks_per_node=2,
        **({"route_weight_before_quant": True} if pre else {}),
    )
    try:
        buf.prepare(32)
        assert not buf.uses_ll and buf._session_backend == "mte"
        assert buf.route_weight_before_quant is buf._plan.pre is pre
        assert buf.topk_weights.shape == (32, 16)
        if mma == "fp4xfp4":
            assert calls == [(True, dict(is_a4w4=True, route_weight_before_quant=pre))]
            assert buf.routed_mode == "a4w4" and buf.x_fp4.shape == (32, 1792)
    finally:
        buf.destroy()


def test_mte_keeps_legacy_hidden_alignment_for_post_weighting(backend):
    group = backend.buffer.group
    buf = api.SymmBuffer(group, 128, 32, 16, 1152, 3072)
    buf.destroy()
    with pytest.raises(ValueError, match="H aligned to 256"):
        api.SymmBuffer(group, 128, 32, 16, 1152, 3072, route_weight_before_quant=True)


def test_mixed_views_share_main_mte_runtime_without_ll(backend):
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    owner = api.SymmBuffer.mixed_ll(backend.buffer.group, 4, 32, 2, 1024, 384)
    try:
        for i, view in enumerate((owner.a8w4, owner.a4w4, owner.a8w8)):
            assert view._runtime is owner._runtime and view._session_backend == "mte"
            assert not view.uses_ll and view._ll_heap_offset == i * (2 << 20)
        assert owner.symmetric_buffer_bytes == 6 << 20
    finally:
        owner.destroy()


def test_ll_and_wave_use_independent_protocol_state(backend):
    buf = backend.buffer
    buf._fallback_bytes = 3 << 20
    buf._ll_channels = 1
    buf._use_ll = True
    plans = []
    native_plan = backend.ext.Plan

    def plan(example, *args, **kwargs):
        plans.append((args[9], args[10], kwargs))
        result = native_plan(example, *args)
        result.context_tensor = object()
        return result

    backend.ext.Plan = plan
    buf._prepare(2, capturing=False, call_backend="mte")
    ll_plan = buf._plan
    buf._prepare(2, capturing=False, call_backend="mte", fallback=True)
    assert buf._plan is not ll_plan
    buf._prepare(2, capturing=False, call_backend="mte")
    assert buf._plan is ll_plan
    assert buf._mte_context is ll_plan.context_tensor
    assert len(plans) == 2
    assert plans[0][:2] == (4096, 2 << 20)
    assert plans[0][2] == {"ll_channels": 1}
    assert plans[1] == (4096 + (2 << 20), 3 << 20, {})
    buf.retain_prepared_plan()
    assert buf._graph_plans[2] is ll_plan
    with pytest.raises(RuntimeError, match="live dispatch"):
        buf.enable_compute_replay()


def test_ll_registration_failure_falls_back_before_post(backend):
    buf = backend.buffer
    buf._use_ll = True
    buf._fallback_bytes = 3 << 20
    calls = []

    def unavailable(*args):
        calls.append(args[:2])
        raise RuntimeError("device registration unavailable")

    backend.ext._WaveWindow = unavailable
    with pytest.warns(RuntimeWarning, match="registration unavailable"):
        buf._bind_window()
    assert calls == [(4096, 2 << 20)]
    assert not buf.uses_ll
    assert buf._registered is None and buf._fallback_bytes == 0
    assert (buf._ll_heap_offset, buf._mte_symm_bytes) == (2 << 20, 3 << 20)


def test_auto_selection_preserves_urma_crossover(peer, monkeypatch):
    ext = SimpleNamespace(ll_device_supported=lambda: True, urma_shape_supported=lambda *args: True)
    monkeypatch.setattr(api, "_extension", lambda: ext)

    def automatic(capacity):
        return backend.ll_eligible(4, 4, 16, 0, 1024, 256, 4, capacity, "fp8xfp4", True)

    assert automatic(255)
    assert not automatic(256)
    assert not automatic(512)
    ext.ll_device_supported = lambda: False
    assert not automatic(32)


def test_ll_resources_follow_topology(peer, monkeypatch):
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    for ep in (2, 4, 8):
        assert backend.ll_eligible(ep, ep, 128, 1, 6144, 3072, 4, 1024, "fp8xfp4", True)
    assert not backend.ll_eligible(16, 8, 128, 1, 6144, 3072, 4, 1024, "fp8xfp4", True)


def test_fp4_vector_pairing_preserves_every_code():
    torch = pytest.importorskip("torch")
    # Exhaust every pair of compressed bytes across the two 128-byte halves.
    pairs = torch.arange(65536, dtype=torch.int32).view(-1, 128)
    packets = torch.cat((pairs % 256, pairs // 256), dim=1).to(torch.uint8)
    original = torch.stack((packets & 15, packets >> 4), dim=-1).flatten(1)
    ll_weights._pair_fp4_vectors_(packets)
    # Device order is one full vector of low nibbles, then a vector of high nibbles.
    assert torch.equal(torch.cat((packets & 15, packets >> 4), dim=1), original)


@pytest.mark.parametrize("packed", [False, True])
def test_s0_ll_streams_and_cache(monkeypatch, packed):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("CPU torch lacks E8M0")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda x, fmt: x))
    owner = SimpleNamespace(num_shared_experts=0)
    # I=256 exercises an incomplete K512 tile in the down projection.
    def projection(n, k):
        w = torch.arange(n * k // 2, dtype=torch.uint8).reshape(1, n, k // 2)
        sf = torch.full((1, n, k // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return (w if packed else api._tilepack_fp4_for_nz_cast(w)), sf

    u, su = projection(512, 1024)
    v, sv = projection(1024, 256)
    routed, empty = (u, v, su, sv), (None,) * 4
    result = ll_weights.streams(owner, routed, empty, packed, False)
    assert result[1] == empty
    assert [t.shape for t in result[0]] == [t.shape for t in routed]
    assert result[0][3].view(torch.uint8).flatten()[0].item() == (127 if packed else 133)
    assert ll_weights.streams(owner, routed, empty, packed, True) is result
    v.add_(1)
    with pytest.raises(RuntimeError, match="Warm up"):
        ll_weights.streams(owner, routed, empty, packed, True)


@pytest.mark.parametrize("packed", [False, True])
def test_ll_pads_gate_up_and_down_as_one_layer(monkeypatch, packed):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("CPU torch lacks E8M0")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda x, fmt: x))
    inner, hidden = 640, 1024

    def projection(up, dense, padded):
        n, k = (inner * 2, hidden) if up else (hidden, inner)
        packing = 1 if dense else 2
        data = torch.arange(n * k // packing, dtype=torch.uint8).view(1, n, -1)
        scale = (torch.arange(n * k // 32, dtype=torch.uint8) % 57 + 80).view(1, n, -1, 2)
        if padded:
            # Independent reference: pad planar gate and up *before* interleaving.
            def extend(x, fill):
                if up:
                    halves = x.reshape(2, inner, -1)
                    return torch.nn.functional.pad(halves, (0, 0, 0, 128), value=fill).reshape(1, -1, *x.shape[2:])
                return torch.nn.functional.pad(x.flatten(2), (0, 128 * x.flatten(2).size(2) // inner), value=fill).reshape(
                    1, n, -1, *x.shape[3:])
            data = extend(data, 0)
            scale = extend(scale, 127 if dense or packed else 121)
        if not dense and up:
            data = api._interleave_gate_up_128(data)
            scale = api._interleave_gate_up_128(scale)
        scale = scale.view(torch.float8_e8m0fnu)
        if dense:
            data = data.view(torch.float8_e4m3fn)
        elif not packed:
            data = api._tilepack_fp4_for_nz_cast(data)
            scale = api._pack_weight_scale_blocks(scale)
        return data, scale

    def layer(dense, padded):
        u, su = projection(True, dense, padded)
        v, sv = projection(False, dense, padded)
        return u, v, su, sv

    def convert(padded):
        owner = SimpleNamespace(num_shared_experts=1)
        routed, shared = layer(False, padded), layer(True, padded)
        panels = ll_weights.streams(owner, routed, shared, packed, False)
        assert ll_weights.streams(owner, routed, shared, packed, True) is panels
        return panels[0] + panels[1]

    for actual, expected in zip(convert(False), convert(True)):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("ep", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("profile", ["dual", "prefill", "deferred"])
def test_mlg_dual_capacity(peer, backend, monkeypatch, ep, profile):
    """One shared heap, two protocol regions. EP128 remains Wave-only."""
    dist, ext = backend.dist, backend.ext
    pg = dist.ProcessGroup()
    pg.size, pg.rank = lambda: ep, lambda: 0
    pg._get_backend = lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: "mlg")
    dist.get_world_size = lambda group: group.size()
    dist.is_initialized = lambda: True
    dist.get_backend = lambda group: "hccl"
    dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value] * len(rows))
    ext.ll_device_supported = lambda: True
    backend.buffer._runtime.stream.synchronize = lambda: None
    ext.buffer_size = lambda *args, **kw: (262 if kw.get("native_ll") else 488) << 20
    ext.max_workspace_bytes = lambda *args, **kw: 8192 if kw.get("native_ll") else 16384
    if profile == "deferred" and ep in (32, 64):
        ext.max_workspace_bytes = lambda *args, **kw: args[5] * 32 if kw.get("native_ll") else 16384
        monkeypatch.setattr(type(backend.buffer.x), "numel", lambda t: t.data.size, raising=False)
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    ext._WaveWindow = lambda *args: SimpleNamespace(
        channels=42, target=lambda: b"x", post=lambda *a: None, finish=lambda: None,
        input=lambda data, scale: data, close=lambda: None)
    calls = []
    orig = ext.Plan

    def plan(x, *args, **kw):
        calls.append((len(x.data), args[4], args[9], args[10], kw.get("ll_channels")))
        return orig(x, *args)

    ext.Plan = plan
    buf = api.SymmBuffer(pg, 576 if ep <= 64 else 640, 4096, 8, 7168, 3072, 1, "fp8xfp4",
                         activation="swiglu_soft_clamp", ranks_per_node=8,
                         route_weight_before_quant=True, _mlg_dual=profile != "prefill",
                         _mlg_prefill=profile == "prefill")
    try:
        assert buf.x.shape[0] == 4096
        assert buf._shared_workspace.shape == (16384,)
        if ep == 128 or profile == "prefill":
            assert not buf.uses_ll and buf._ll_inputs is None
            assert buf._fallback_bytes == 0
            return
        assert buf.uses_ll and buf._ll_inputs[0].shape == (1024, 7168)
        for n in [96, 1024, 1025, 4096, 96]:
            buf._prepare(n, capturing=False, call_backend="mte")
            if profile == "deferred" and ep in (32, 64):
                assert buf._plan.workspace_tensor.shape == ((16384 if n == 96 else 32768),)
            else:
                assert buf._plan.workspace_tensor is buf._shared_workspace
        assert calls == [
            (96, 1024, 4096, 262 << 20, 42),
            (1024, 1024, 4096, 262 << 20, 42),
            (1025, 4096, 4096 + (262 << 20), 488 << 20, None),
            (4096, 4096, 4096 + (262 << 20), 488 << 20, None),
        ]
    finally:
        buf.destroy()


def test_mlg_dual_combined_limit():
    def size(*args, **kw):
        return (262 if kw.get("native_ll") else args[2]) << 20

    ext = SimpleNamespace(buffer_size=size)
    assert api._mlg_windows_fit(ext, 32, 18, 762, 8, 7168)
    assert not api._mlg_windows_fit(ext, 32, 18, 763, 8, 7168)
