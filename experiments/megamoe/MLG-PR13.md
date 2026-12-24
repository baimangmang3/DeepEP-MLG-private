# Hybrid V1 模型接入与动态 BS 验证

本版基于 `mlg` 的 `dec5c3d`，保留 Hybrid V1 双缓冲内核（`3899c94`）和不同 rank 的 BS 自动对齐。大容量 MLG 会话可按步切换 LL 和 Wave。`main` 是 [Ascend/DeepEP](https://github.com/Ascend/DeepEP) 上游快照，便于后续对照。开发分支沿用以下 PR 的历史版本。

本版基于 [Ascend/DeepEP PR #13](https://github.com/Ascend/DeepEP/pull/13) 的 `f19a3230f516ba226e03f1781dd313a99b63b824`。保留 Hybrid LL 的分发、面板流水、回传及普通 Wave 路径。与原生 MLG `1c70722` 分支独立，不叠加 TileLang 试验。先做同模型对照，暂不替换服务。

## 环境和安装

在独立的 Linux aarch64、Ascend 950、CPython 3.12 环境使用与构建一致的 torch 2.13.0、torch-npu 2.13.0 和 CANN 9.3.0。加载匹配的 CANN 环境和驱动。随包提供原生扩展及 SHMEM，运行无需另编 CATLASS。清理外部 SHMEM 预加载和旧源码 PYTHONPATH。和历史包的分发名相同，不能在同一环境混装或复用旧进程。切回时恢复整套原镜像和 wheel 并重启进程。

使用从本分支构建、包含下述 `auto_bs` 接口的 wheel。旧版同名 wheel 可能没有该参数。在已安装框架依赖的隔离环境中指定 wheel 的完整路径并核对接口。

```bash
python -m pip install --no-index --no-deps --force-reinstall "${MLG_WHEEL:?请先指定本分支构建的 wheel 路径}"
python - <<'PY'
import inspect
from deep_ep_experimental.megamoe.mlg_inference import MlgInference
print(inspect.getfile(MlgInference))
assert "auto_bs" in inspect.signature(MlgInference).parameters
from deep_ep_experimental.megamoe import api
assert "_mlg_dual" in inspect.signature(api.SymmBuffer).parameters
PY
```

扩展协议 16。先导入框架，再加载包内 SHMEM、设备库及 DeepEP 扩展。核对实际加载位置，若指向历史包或外部 libshmem，请先退出该进程排查。

## 模型与输入

本候选对齐 H=7168、I=3072、576 个逻辑路由专家、TopK=8，每卡 1 个 FP8 共享专家，SwiGLU soft clamp=7。A8W4 与 A8W8 共用 wheel，分别创建会话。A8W4 量化前乘需与模型配置完全一致。LL 与 Wave 的 MLG 前乘路径均按 BF16 舍入激活，再用 FP32 乘路由权重、量化。共享激活做相同舍入，不乘路由权重。不能为了命中 LL 改动模型原有乘权语义。A8W8 使用普通 MX Wave，前乘关闭。**A8W8 等长 BS96 设备精度校验未通过，当前仅供排查。**未给 A4W4 新增 soft clamp。

```python
from deep_ep_experimental.megamoe.mlg_inference import MlgInference

# 各 rank 按相同顺序初始化。在图外完成权重准备和实际前向预热。
# 同进程兼顾长短请求时，先确认最大容量的工作区可分配。只做短 Decode 可选 256。
moe = MlgInference(ep_group, "A8W4", capacity=4096, preweight=True, clamp=7.0, auto_bs=True)
local_ids = moe.layout.local_expert_ids(ep_group.rank())
layer = moe.prepare_layer(w1_pair, w2_pair, shared_w1_pair, shared_w2_pair)
# 每步图外收集一次。输入只含本卡有效行，空 rank 也执行相同调用。
step = moe.prepare(x.shape[0])
y = moe.forward(layer, x, x_sf, ids, gates, step=step, check=True)
assert y.shape == (x.shape[0], 7168)
print(moe.buffer.uses_ll, moe.buffer.last_launched_ll, moe.buffer.last_launched_backend)
# 稳态重复使用 layer，图内关闭 check。所有请求结束后，各 rank 同序销毁。
moe.destroy()
```

- 先按 local_ids 读取本卡路由专家。权重对为原始 ND 权重与 E8M0 scale。两层 (N,K) 分别为 (6144,7168)、(7168,3072)。FP4 为 int8/uint8 [E_local,N,K/2]，FP8 为 E4M3FN [E_local,N,K]，scale 为 [E_local,N,K/64,2]。共享的 E_local=1。禁止将上一版本的 NZ 或已重排权重作为 ND 输入。
- x 为 E4M3FN [B,7168]，x_sf 为 E8M0 [B,224]，ids 为 int32 [B,8]，每行是互异的全局逻辑 ID 0 至 575。gates 为 FP32 [B,8]，输出 BF16 [B,7168]。各输入放在当前 rank 的设备上。
- 每层只准备一次。LL 面板缓存在对应层，首次调用会额外转换和占用显存，需逐层预热并检查整模峰值。换权或修改 scale 时用原始权重新 prepare_layer，更新引用并重新预热。禁止在途修改，推理张量可能没有版本计数。
### 不同 rank 使用不同 BS

全组同时开启 `auto_bs=True`。例如本步各卡交替输入 93、104 行，组内执行 104 行，封装将缺少的 11 行补为零输入、单位 scale、零路由权重，轮转分配合法专家 ID。每卡只返回本地有效行。空 rank 继续参与通信并处理发给本卡的专家任务。全组为零时跳过内核。

- 让同一会话内的多层复用本步的 `step`，前提是各 rank 行数和顺序不变。直接调用 `forward` 而省略 `step` 会在每层重新收集长度。自动收集走 StoreGroup 或 EP 进程组，读回长度会有主机等待。
- 调度器已有全组长度时，可用 `step = moe.prepare(x.shape[0], lengths=ep_lengths)` 省去收集。所有 rank 必须提供相同的 CPU 整数列表或元组，按 EP 组内 rank 排序。长度不一致可能导致集体通信挂起。已预热的形状可用 `moe.plan_step` 只生成计划。
- 图捕获前完成长度收集和预热，捕获时显式传入 `step` 并关闭 `check`。全组长度向量变化时重建计划，静态图须重新匹配或捕获。不可仅以本卡 BS 或最大 BS 缓存计划。动态图整网尚未验证。
- 原调用方式默认 `auto_bs=False`。等长时直接前向，不等长时显式传入一致的 `padded_bs`。自动模式禁止传入 `padded_bs`。

### dec5c3d 历史动态 BS 回归范围（未解耦容量）

A8W4 前乘，H7168、I3072、TopK8、576 路由专家、1 个共享专家。每组交替分配两档行数，覆盖 93/104、104/93、93/96、0/104、全空、255/256、256/257、0/257、随机及热专家等。有效输出与手工补齐对照逐元素一致，另以每个非空 rank 的固定首行对照 CPU。表中误差为抽样相对 L2 最大值。路径列为非空步最后一次调用的上报值。

| EP | capacity | 步数 | rank × 步 | 抽样误差 | 路径 |
|---|---|---|---|---|---|
| 8 | 256 | 16 | 128 | 0.0438% | LL |
| 16 | 256 | 16 | 256 | 0.0561% | LL |
| 32 | 256 | 16 | 512 | 0.1725% | LL |
| 8 | 4096 | 19 | 152 | 0.0438% | Wave |

4096 容量另测了 1024/2048、2047/4096 和回切 93/104。主机测试 `test_mlg_hybrid.py` 和 `test_mlg_uneven.py` 共 58 项通过。动态 BS 在 EP64 未上板，EP128 只做主机白盒。A8W8 在 EP32 等长 BS96 的首组 CPU 对照失败，尚未完成不等长验证。未测动态 BS 的时延、降频或整网吞吐。下文 219.7045 µs 仅为历史等长结果。

## 大容量 MLG 会话的路径选择

模型继续通过 `MlgInference.prepare_layer` 和 `MlgInference.forward` 使用同一个实例。两条路径共享工作流、计算工作区及同一层的准备权重。通信区、输入地址和执行计划按路径区分。模型无需切换 buffer。不要绕开封装直接写大容量 `buffer.x` 并期望命中 LL，该地址属于 Wave。

- `capacity > 1024` 且双窗口可用时，按整个 EP 组本步对齐行数选路。自动模式取全组最大行数，手动模式取约定的 `padded_bs`。1 至 1024 行尝试 LL，超过 1024 行走 Wave。超过容量时整步的所有块均走 Wave，包括不足 1024 行的尾块。全空步不发内核，请勿读取上次调用的路径作判断。
- `capacity ≤ 1024` 沿用旧版逐块选择。例如 4096/256 分 16 次调用。纯 Decode 负载仍建议按显存和实际 BS 选择较小容量。
- LL 需要 A8W4 路由、单个 FP8 共享专家、激活量化前乘、H7168、I3072、576 个路由专家、TopK8 和 EP8/16/32/64。使用 `DEEPEP_MEGAMOE_BACKEND=auto`。跨机每机 8 卡，需 UDMA、匹配的 HCCL 组及 rank 顺序，建议 `DEEPEP_MEGAMOE_RESOURCE_MODE=dedicated`。单机仍检查后端和硬件能力。强制 `mte` 禁用 LL。切勿为了 LL 改动模型乘权语义。
- 设备支持两条路径时，4096 容量的 LL 与 Wave 通信区分别为 262、488 MiB。两个分区合计超过 1 GiB 时，若独立 Wave 可用，保留整容量 Wave。8192 容量已在主机测算超过双窗口上限。双窗口不会把两份工作区相加，按两者最大值预分配。4096 容量每卡工作区 EP8/16/32/64 分别约 9.31/18.39/36.56/72.91 GiB，另计模型、通信、面板权重缓存与运行时。容量查询不保证整网能分配。
- `uses_ll` 表示 LL 窗口已注册。非空前向后用 `last_launched_ll` 和 `flash_schedule["uses_ll"]` 检查最新调用。LL 和 Wave 均可能显示 `mte_optimized`。两条路径都须按实际形状在图外预热。权重转换不兼容可能触发全组回退，也可能报告错误。
- EP128 仅白盒，Decode BS≤2048。每机 36 个真实专家，前四卡各 5 个、后四卡各 4 个。每卡补齐 5 个物理槽，共 640 槽。封装映射逻辑 ID，填充槽不参与路由。不要将 640 当作模型逻辑专家总数，也不要用普通 576 等分 benchmark 验证此档。

### 本版验证

主机测试 198 项通过，包括双窗口容量检查、不同路径计划选择和缓存复用。EP8/16/64 仅复核新逻辑的主机分支，EP128 仅白盒验证保持 Wave。尚未验证本版整网、图重放和降频。A8W8 仍有历史精度问题。

EP32 四机实测使用 PyTorch 2.13.0，A8W4 前乘、FP8 共享，`auto_bs=True`，同一会话 `capacity=4096`。共 25 步 × 32 rank。20 步 LL、4 步 Wave、1 步全空。检查了逐卡输出与显式补齐对照、无计划重复执行、固定首行 CPU 参考、工作区指针和设备计划。有效行与同路径显式补齐逐元素一致，抽样相对 L2 最大值 0.1725%。没有检测到共卡。

| 各卡交替行数 | 本步路径 |
|---|---|
| 93/104、0/104、1023/1024 | LL |
| 1024/1025、0/1025、2047/4096 | Wave |
| 0/4097 | Wave 分两块，尾块 1 行 |
| 回切 96/96 | LL，32 卡结果摘要与首次一致 |

### EP32 同会话内核时延

同一组权重、路由、前乘和补齐后的 FP8 数据，用大输入区调用 Wave，与模型封装选出的 LL 对照。两档均为 `capacity=4096`。按 Wave、LL、LL、Wave 顺序，每块预热 10 次、测 30 次，timer 关闭，清 L2 且跨卡对齐。每次取 32 卡最大内核时延，每路径 60 点。表中单位为 µs。

| 各卡有效行数 | Wave P50 / P95 | LL P50 / P95 | P50 降幅 |
|---|---|---|---|
| 96 | 349.390 / 351.863 | 284.588 / 287.224 | 18.55% |
| 93/104 交替 | 351.432 / 353.512 | 316.744 / 320.631 | 9.87% |

两组的 Wave 和 LL 输出比较相对 L2 均为零。各卡 profiler 内核名分别为 `mega_moe_optimized_kernel` 和 `mega_moe_panel_kernel`。仅统计设备内核，不含长度交换、Python 封装、输入准备、权重预热或整网开销。这组数据不能替代 EP64 验收。

## 原适配版的离线验证

- 314 项 MegaMoE 主机测试和 21 项加载器测试通过。隔离安装、包内 SHMEM、扩展导入、主机容量接口通过。未执行 NPU 工作负载。
- CPU 白盒使用窄张量及模拟前向检查形状、补齐、分块、专家映射，使用实际 H/I 调用主机容量接口。EP8/16/32/64 两种精度覆盖 BS 1、7、16、23、24、32、48、64、96、120、128、192、255、256、257、512、768、1024、2048、3072、4096。EP128 截至 2048。共 206 组，满行、少一行、空 rank 合计 618 次检查。交付目录中 whitebox13.csv 和 sizing13.csv 分列封装与容量结果，LL 请求值仅用于估算。

## MLG 面板双缓冲开发版

A8W4 前乘、soft clamp、Hybrid LL 路径下，对实际 BS 65 至 128 且有效行数不超过 128 的上投影面板，两个原有 64 KiB 槽按全任务序号交错使用。AIC 和 AIV1 采用相同序号，包含中间的 GMM2。超过 128 行的热专家仍用上下半块。保留原有 FIX 完成及 UB 归还协议。没有新增模型参数，权重格式、量化、精度和 workspace 接口保持不变。

重复测试请以同一进程配置、同输入对照父版 e21f513。固定 EP64、BS96、capacity=256、A8W4 前乘、均衡路由，PyTorch 2.13.0，每次清 L2 并跨卡对齐，取 64 卡最慢值。独立两轮每轮 2 块，每块预热 10 次、采样 30 次，timer 关闭。父版 LL 的 P50/P95 为 223.9950/226.9203 µs，开发版为 219.7045/223.0679 µs。开发版数据来自替换同一 wheel 内单独重编的设备库。每卡抽查 8 行，逐卡通过重复前向，输出摘要与父版一致。不能外推为整网或其他形状性能。

### 历史等长及显式补齐版本的回归边界

- EP64 A8W4 前乘 BS96 的两轮计时输出逐卡摘要一致。以第一轮 64 卡输出离线复算全部 6,144 行 CPU 参考，逐行相对 L2 最大 0.6425%，P99 0.1787%，2% 门限内全部通过。
- 以相同内核重新编译完整 wheel，在 EP16 和 EP32 分别使用同一 A8W4 前乘会话和 capacity=256。BS 1、16、32、64、65、93、96、104、127、128、129、192、256、257、512，另测 BS96 随机和热专家，再回到均衡。104 档用不同 rank 的 93 和 104 行补齐，257 和 512 行使用多块。18 组逐卡输出重放一致，每次每卡固定一行对 CPU 参考，最大相对 L2 在 EP16 为 0.0561%，在 EP32 为 0.1725%。最后一块均命中 LL。这组未计时。
- 该 wheel 的 Python 封装在 PyTorch 2.13 上另做 CPU 自检，模拟通信与底层执行，覆盖 A8W4/A8W8、EP8/16/32/64/128、跨容量、空 rank 和虚槽。EP128 只做白盒，未上板。尚未完成的设备验证包括 EP8、A8W8、4096 容量和整网。不要用 CPU 自检或单算子结果替代模型验证。
