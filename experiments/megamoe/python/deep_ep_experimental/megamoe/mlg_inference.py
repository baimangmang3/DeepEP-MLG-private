"""MLG inference helpers. No device initialization on import.

The kernel API and original package exports stay unchanged. The model supplies
real local ND experts in local_expert_ids() order, before any tiling.
"""
from dataclasses import dataclass
from . import api
from .validation import check_routing, collective_check

EP = (8, 16, 32, 64, 128)
PRECISIONS = {"A8W4": "fp8xfp4", "A8W8": "fp8xfp8"}


@dataclass(frozen=True)
class ExpertLayout:
    ep: int
    experts: int = 576

    def __post_init__(self):
        if type(self.ep) is not int or self.ep not in EP:
            raise ValueError("EP must be 8, 16, 32, 64 or 128")
        if type(self.experts) is not int or not self.ep <= self.experts <= self.ep * 128:
            raise ValueError("Expected between 1 and 128 physical expert slots per rank")

    @property
    def slots(self):
        return (self.experts + self.ep - 1) // self.ep

    @property
    def physical_experts(self):
        return self.slots * self.ep

    def local_expert_ids(self, rank):
        if type(rank) is not int or not 0 <= rank < self.ep:
            raise ValueError("Invalid EP rank")
        # Spread extra experts over nodes, then across local ranks.
        node, lane = divmod(rank, 8)
        per_node, rem = divmod(self.experts, self.ep // 8)
        first = node * per_node + min(rem, node)
        n, extra = divmod(per_node + int(node < rem), 8)
        start = first + lane * n + min(lane, extra)
        return tuple(range(start, start + n + int(lane < extra)))

    def physical_ids(self):
        lut = [-1] * self.experts
        for rank in range(self.ep):
            for slot, expert in enumerate(self.local_expert_ids(rank)):
                lut[expert] = rank * self.slots + slot
        return tuple(lut)

    def pad_pair(self, rank, pair):
        """Append unreachable zero experts to raw, unformatted weight/scale tensors."""
        import torch
        count = len(self.local_expert_ids(rank))
        weight, scale = pair
        if weight.ndim != 3 or scale.ndim != 4 or weight.shape[0] != count or scale.shape[0] != count:
            raise ValueError("Load raw local ND weights and E8M0 scales in local_expert_ids order")
        if scale.dtype != torch.float8_e8m0fnu or scale.shape[-1] != 2:
            raise TypeError("Expected E8M0 [local,N,K/64,2]")
        if self.slots == count:
            return weight, scale

        def padded(t, fill):
            if t.element_size() != 1:
                raise TypeError("Expected byte-sized raw data")
            data = t.contiguous().view(torch.uint8)
            tail = data.new_full((self.slots - count, *data.shape[1:]), fill)
            return torch.cat((data, tail), dim=0).view(t.dtype)

        return padded(weight, 0), padded(scale, 127)


def chunk_sizes(bs, capacity):
    if type(bs) is not int or type(capacity) is not int or bs <= 0 or not 1 <= capacity <= 65536:
        raise ValueError("Use positive integer BS and a capacity in [1,65536]")
    q, r = divmod(bs, capacity)
    return (capacity,) * q + ((r,) if r else ())


@dataclass(frozen=True)
class StepPlan:
    """Local view of one EP step. Reuse only across layers of the same step."""
    owner: object
    local_bs: int
    total: int
    # (execution rows, local valid rows, first padding route in the cyclic table)
    chunks: tuple


def _plan(owner, lengths, rank, capacity, experts, topk):
    if any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("Every EP length must be a non-negative integer")
    total = max(lengths)
    start = 0
    chunks = []
    for size in chunk_sizes(total, capacity) if total else ():
        valid = min(size, max(0, lengths[rank] - start))
        # Build an exclusive prefix of missing rows *within this chunk*.
        # Ranks that completed earlier still receive and return their expert work.
        before = sum(size - min(size, max(0, n - start)) for n in lengths[:rank])
        chunks.append((size, valid, before * topk % experts))
        start += size
    return StepPlan(owner, lengths[rank], total, tuple(chunks))


@dataclass(frozen=True)
class Layer:
    precision: str
    routed: tuple
    shared: tuple
    layout: ExpertLayout
    rank: int


class MlgInference:
    """One collective instance per precision. Enable auto_bs on all EP ranks for uneven rows."""

    def __init__(self, group, precision, *, capacity=256, experts=576, hidden=7168,
                 intermediate=3072, topk=8, preweight=False, clamp=7.0, auto_bs=False,
                 prefill_only=False):
        import torch
        import math
        self.layout = ExpertLayout(group.size(), experts)
        self.rank = group.rank()
        self._group = group
        self._step_owner = object()
        self._staged_tail = None
        self._captured_tail = False
        self.auto_bs = auto_bs
        if type(prefill_only) is not bool:
            raise TypeError("prefill_only must be bool")
        self.prefill_only = prefill_only
        self.precision = precision
        self.capacity = capacity
        self.clamp = float(clamp)
        self.hidden, self.topk = hidden, topk
        self.intermediate = intermediate
        if precision not in PRECISIONS or not math.isfinite(self.clamp) or self.clamp <= 0:
            raise ValueError("Use A8W4 or A8W8 with a positive finite soft clamp")
        if preweight and (precision != "A8W4" or topk > 8):
            raise ValueError("Pre-quantization weighting requires A8W4 and TopK <= 8")
        chunk_sizes(1, capacity)
        if type(auto_bs) is not bool or not 1 <= topk <= experts:
            raise ValueError("Expected boolean auto_bs and 1 <= topk <= experts")
        self.buffer = api.SymmBuffer(
            group, self.layout.physical_experts, capacity, topk, hidden, intermediate,
            num_shared_experts=1, mma_type=PRECISIONS[precision], activation="swiglu_soft_clamp",
            ranks_per_node=8, route_weight_before_quant=preweight, _mlg_dual=not prefill_only,
            _mlg_prefill=prefill_only)
        self._lookup = None
        if self.layout.physical_experts != experts:
            self._lookup = torch.tensor(self.layout.physical_ids(), device=self.buffer.x.device, dtype=torch.int32)
        if auto_bs:
            # Traverse by slot, then by destination. Omit EP128's dummy slots.
            cycle = sorted(self.layout.physical_ids(), key=lambda i: (i % self.layout.slots, i))
            repeats = 1 + (capacity * topk + experts - 1) // experts
            self._padding = torch.tensor(cycle * repeats, device=self.buffer.x.device, dtype=torch.int32)

    def plan_step(self, local_bs, *, lengths=None):
        """Agree on one step outside capture, or consume trusted EP-ordered CPU lengths."""
        if not self.auto_bs:
            raise ValueError("Enable auto_bs on the whole EP group to use plan_step")
        if lengths is None:
            if self.buffer._stream_is_capturing():
                raise RuntimeError("Pass an EP step plan prepared before capture")
            value = local_bs if type(local_bs) is int and 0 <= local_bs < 2**31 else -1
            if isinstance(self._group, api.StoreGroup):
                lengths = self._group.all_gather(value, "MLG step lengths")
            else:
                import torch
                import torch.distributed as dist
                device = self.buffer.x.device if dist.get_backend(self._group) != "gloo" else "cpu"
                src = torch.tensor([value], device=device, dtype=torch.int32)
                dst = src.new_empty(self.layout.ep)
                gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
                gather(dst, src, group=self._group)
                lengths = dst.tolist()
        if not isinstance(lengths, (tuple, list)) or len(lengths) != self.layout.ep:
            raise ValueError("Supply one CPU integer per rank in EP group order")
        plan = _plan(self._step_owner, tuple(lengths), self.rank, self.capacity, self.layout.experts, self.topk)
        if type(local_bs) is not int or local_bs != plan.local_bs:
            raise ValueError("Local BS disagrees with EP step lengths")
        return plan

    def prepare(self, bs, *, lengths=None):
        self._staged_tail = None
        if self.auto_bs:
            step = self.plan_step(bs, lengths=lengths)
            total = step.total
            sizes = (c[0] for c in step.chunks)
        else:
            if lengths is not None:
                raise ValueError("lengths requires auto_bs")
            step, total, sizes = None, bs, chunk_sizes(bs, self.capacity)
        b = self.buffer
        for n in dict.fromkeys(sizes):
            if getattr(b, "_ll_inputs", None) is not None and total > b._ll_rows:
                b.prepare(n, _wave_only=True)
            else:
                b.prepare(n)
        return step

    def prepare_layer(self, l1, l2, shared_l1, shared_l2):
        import torch
        local = len(self.layout.local_expert_ids(self.rank))
        for a, b, shared in ((l1, l2, False), (shared_l1, shared_l2, True)):
            for (w, sf), n, k in ((a, 2*self.intermediate, self.hidden),
                                  (b, self.hidden, self.intermediate)):
                count = 1 if shared else local
                fp4 = not shared and self.precision == "A8W4"
                if w.dtype not in ((torch.int8, torch.uint8) if fp4 else (torch.float8_e4m3fn,)):
                    raise TypeError("Wrong routed/shared weight dtype")
                if tuple(w.shape) != (count, n, k//2 if fp4 else k):
                    raise ValueError("Invalid ND weight shape")
                if sf.dtype != torch.float8_e8m0fnu or tuple(sf.shape) != (count, n, k//64, 2):
                    raise ValueError("Invalid E8M0 scale shape")
        # Tag the prepared GMM1 handle only. The panel cache dies with the
        # layer and never aliases the cache of another layer on this buffer.
        ll = getattr(self.buffer, "uses_ll", False)
        # A preweighted Wave plan also excludes the legacy planar kernel.
        tiled = ll or (self.prefill_only and self.buffer.route_weight_before_quant)
        routed = api.transform_weights_for_mega_moe(
            self.layout.pad_pair(self.rank, l1), self.layout.pad_pair(self.rank, l2),
            activation="swiglu_soft_clamp", layout="tiled" if tiled else "auto", keep_planar=not tiled)
        if ll:
            from types import SimpleNamespace
            routed[0]._mlg_panel_cache = SimpleNamespace(num_shared_experts=1)
        shared = api.transform_weights_for_mega_moe(
            shared_l1, shared_l2, activation="swiglu_soft_clamp", shared=True)
        return Layer(self.precision, routed, shared, self.layout, self.rank)

    def forward(self, layer, x, x_sf, ids, gates, *, check=False, padded_bs=None, step=None):
        """MXFP8 input, logical int32 IDs, FP32 gates. check=True synchronizes outside capture."""
        import torch
        b = self.buffer
        if (layer.precision, layer.layout, layer.rank) != (self.precision, self.layout, self.rank):
            raise ValueError("Layer does not match this EP rank and precision")
        bs = x.shape[0]
        if self.auto_bs:
            if padded_bs is not None:
                raise ValueError("Do not pass padded_bs in auto_bs mode")
            if step is None:
                step = self.plan_step(bs)
            if not isinstance(step, StepPlan) or step.owner is not self._step_owner or step.local_bs != bs:
                raise ValueError("Step plan must match this session and local BS")
            total = step.total
        else:
            if step is not None:
                raise ValueError("step requires auto_bs")
            total = bs if padded_bs is None else padded_bs
            if type(total) is not int or total < bs:
                raise ValueError("padded_bs must cover the local input")
        for t, shape, dtype in ((x, (bs,self.hidden),torch.float8_e4m3fn),
                                (x_sf, (bs,self.hidden//32),torch.float8_e8m0fnu),
                                (ids, (bs,self.topk),torch.int32), (gates, (bs,self.topk),torch.float32)):
            if tuple(t.shape) != shape or t.device != b.x.device or t.dtype != dtype:
                raise ValueError(f"Expected {shape}, {dtype} on {b.x.device}")
        if check:
            problem = None
            try:
                check_routing(ids.cpu().tolist(), gates.cpu().tolist(), self.layout.experts, self.topk)
            except Exception as exc:
                problem = str(exc)
            collective_check(b.group, "MLG logical routes", problem, total)
        y = torch.empty((total,self.hidden), dtype=torch.bfloat16, device=x.device)
        start = 0
        chunks = step.chunks if step is not None else (
            (size, min(size, max(0, bs - i*self.capacity)), 0)
            for i, size in enumerate(chunk_sizes(total, self.capacity))
        )
        # Use the EP-wide execution length, never the local number of valid
        # rows. A short tail of a large step stays on the same Wave path.
        registered = getattr(b, "_ll_inputs", None)
        short = registered is not None and total <= b._ll_rows
        data, scales = registered if short else (b.x, b.x_sf)
        # A dedicated LL buffer registers x/x_sf directly. Only a buffer
        # shared with a larger Wave allocation needs a separate _ll_inputs.
        ll_window = registered is not None or getattr(b, "uses_ll", False)
        # Only a consecutive eager invocation using this exact step may
        # reuse zero-gate tails. Never depend on Python state during replay.
        previous = self._staged_tail
        self._staged_tail = None
        tail = None
        reuse = False
        if ll_window and not self._captured_tail:
            capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
            if capture is None or capture():
                # Replaying a captured call can overwrite this buffer without
                # a Python callback. Disable reuse for the rest of its life.
                self._captured_tail = True
            elif step is not None and len(chunks) == 1 and bs < total <= b._ll_rows:
                stream = torch.npu.current_stream(data.device)
                tail = (step, stream, data, scales, b.topk_idx, b.topk_weights)
                reuse = (previous is not None and previous[0] is step and previous[1] == stream
                         and all(x is y for x, y in zip(previous[2:], tail[2:])))
        for n, valid, offset in chunks:
            pos = slice(start, start+n)
            if valid < n and not reuse:
                data[valid:n].view(torch.uint8).zero_()
                scales[valid:n].view(torch.uint8).fill_(127)
                if step is not None:
                    pad_ids = self._padding[offset:offset + (n-valid)*self.topk].view(n-valid, self.topk)
                else:
                    pad_ids = (self._lookup[:self.topk] if self._lookup is not None else
                               torch.arange(self.topk, device=x.device, dtype=torch.int32))
                b.topk_idx[valid:n].copy_(pad_ids.expand(n-valid, -1))
                b.topk_weights[valid:n].zero_()
            routed_ids = ids[pos]
            if self._lookup is not None and valid:
                routed_ids = self._lookup.index_select(0, routed_ids.reshape(-1).long()).reshape(valid, self.topk)
            if valid:
                b.topk_idx[:valid].copy_(routed_ids)
                b.topk_weights[:valid].copy_(gates[pos])
                data[:valid].copy_(x[pos])
                scales[:valid].copy_(x_sf[pos])
            if short:
                api._run((data[:n], scales[:n]), b.topk_idx[:n], b.topk_weights[:n], *layer.routed, b,
                         shared_l1_weights=layer.shared[0], shared_l2_weights=layer.shared[1],
                         out=y[pos], activation_clamp=self.clamp, soft_clamp=True)
            else:
                api.fp8_fp4_mega_moe(y[pos], *layer.routed, b, *layer.shared,
                                    activation="swiglu_soft_clamp", activation_clamp=self.clamp)
            start += n
        self._staged_tail = tail
        return y[:bs]

    def destroy(self):
        self._staged_tail = None
        self.buffer.destroy()
