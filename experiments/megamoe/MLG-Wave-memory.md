# DeepEP MLG W06 出包与模型接入

[远端分支 release/mlg-w06](https://github.com/baimangmang3/DeepEP-MLG-private/tree/release/mlg-w06) 提供原生 DeepEP 源码、依赖锁和构建验包脚本。算子实现与 W06 `e7419fd` 一致。公开提交更新了文档和出包工具，直接用下面的分支即可，无需补丁或 ZIP。

**适用场景** 为 Ascend 950 上的 MLG A8W4 前乘推理。一个 wheel 兼顾动态 BS、多 EP、Decode 和 Prefill。原包 EP64 BS96 单算子 P50 为 **200.14 µs**，来自默认双路径会话。独立 Prefill 使用不同的执行路径，不能用它复现这个数字。

## 1. 构建一份 wheel

在能访问 GitHub、raw.githubusercontent.com、GitCode 和 PyPI 或配置好的 Python 镜像源的编译机上操作。先激活独立 Python 环境，装好匹配的框架和 CANN。使用 Bash、可执行且支持软链接的本地工作盘，路径避免空格。

| 环境 | 要求 |
|---|---|
| 系统 | Linux aarch64，Ascend 950，目标 dav-3510 |
| Python | CPython 3.12，含开发头文件与 pip |
| 框架 | torch 2.13.0、torch-npu 2.13.0、C++11 ABI=1。原环境为 torch 2.13.0+cpu 和 torch-npu 2.13.0 |
| 开发套件 | CANN 9.3.0，含 Bisheng、ACL、Tensor API 头文件和匹配的驱动运行库 |
| 工具 | Git、GNU Make、C/C++ 编译器、CMake ≥ 3.20、tar、sha256sum。原环境使用 GCC 12.3.1 和 CMake 4.4.4 |

```bash
git clone --depth 1 --single-branch --branch release/mlg-w06 \
  https://github.com/baimangmang3/DeepEP-MLG-private.git DeepEP-W06
cd DeepEP-W06
git rev-parse HEAD
export PYTHON="$(command -v python3)"
export CANN_ENV=/usr/local/Ascend/cann/set_env.sh  # 改为本机的环境脚本
export CMAKE_BUILD_PARALLEL_LEVEL=4
export W06_OUT="$PWD/../w06-out"
bash tools/w06/build.sh
```

若已加载正确的 CANN 且 `ASCEND_HOME_PATH` 有效，可执行 `unset CANN_ENV`。每次构建都会用当前 HEAD 在新目录取出干净源码，未提交的算子修改不会进入 wheel。构建脚本自动拉取并校验依赖，在临时目录安装构建工具，编译 SHMEM、生成 wheel、临时安装并检查扩展加载和主机分块计划。整个过程不启动多卡推理，也不替换服务环境中的包。

只在看到 `W06_BUILD_OK /实际路径/W06.XXXXXXXX/dist` 后取包。该目录包含 wheel、本文、实际提交记录 `refs.json`、构建信息 `build_info.json` 和 `SHA256SUMS`。日志位于同级的 `build.log`。如果只想检查依赖网络和源码，在仓库根目录单独运行 `bash tools/w06/build.sh --prepare-only`。出现 `W06_PREPARED` 仅代表下载及校验完成，正式构建还会重新取依赖。

### 依赖与开关

| 组件 | 固定提交或版本 |
|---|---|
| CATLASS | `2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1` |
| SHMEM | `5dd4c3710b5a272f97ca18240472e1fe50635c7a`，fixed metadata |
| DeepJIT | `65f513952b8771408a19202f65e36398522db6db` |
| fmt | `40626af88bd7df9a5fb80be7b25ac85b122d6c21` |
| 其他 | nlohmann/json 3.11.3，7 个 Python 构建依赖及 SHA256 见 `tools/w06/requirements.lock` |

脚本使用 Release、MegaMoE ON、Timer OFF、Dispatch JIT OFF、EP GMM Fused OFF、BF16 forward schedule 0。请保留这些开关。模型运行端无需再次编译 CATLASS 或 SHMEM。若编译内存不足可将并发降到 2。若校验失败，检查镜像源能否提供锁定提交和文件，避免直接切换到最新依赖。

## 2. 安装与回退

同一 EP 组各卡安装完全相同的 wheel。不同版本文件名可能相同，按新包自己的 SHA256 核对。在目标容器加载匹配的 CANN，退出旧模型进程，移除旧源码 PYTHONPATH 和外部 SHMEM 预加载，保留旧 wheel 或原镜像。进入上一步输出的 dist 目录，在目标 Python 环境执行以下命令。

```bash
sha256sum -c SHA256SUMS
python3 -m pip install --no-index --no-deps --force-reinstall ./ascend_deepep-*.whl
python3 -I - <<'PY'
import inspect, torch, torch_npu
from deep_ep_experimental.megamoe import api
from deep_ep_experimental.megamoe.mlg_inference import MlgInference
print(torch.__version__, torch_npu.__version__, api._extension().__file__)
assert {"auto_bs", "prefill_only", "capacity"} <= set(inspect.signature(MlgInference).parameters)
PY
```

重启服务前检查扩展路径指向本次安装。回退时恢复原镜像或旧 wheel，按旧接口移除不支持的参数，再重启服务。原包和重编包的时间戳、源码指纹或二进制摘要可能不同，验包通过仍需复验精度和性能。

## 3. 模型接入

规格为 H7168、I3072、576 个逻辑路由专家、TopK8、每卡 1 个 FP8 共享专家、SwiGLU soft clamp 7。示例针对量化前乘模型，后乘模型应保留自身语义。全组按相同顺序创建一个会话，每层预处理一次权重，逐步复用。

```python
from deep_ep_experimental.megamoe.mlg_inference import MlgInference

moe = MlgInference(
    ep_group, "A8W4", experts=576, hidden=7168, intermediate=3072, topk=8,
    capacity=2048, preweight=True, clamp=7.0, auto_bs=True, prefill_only=False,
)
local_ids = moe.layout.local_expert_ids(ep_group.rank())
# 按 local_ids 取出本卡专家。四个参数各为 (ND 权重, scale)。
layer = moe.prepare_layer(w1_pair, w2_pair, shared_w1_pair, shared_w2_pair)
# 每步在捕图外协商一次，空 rank 同样参与。该步各层共用 step。
step = moe.prepare(x.shape[0])
y = moe.forward(layer, x, x_sf, ids, gates, step=step, check=True)
print(moe.buffer.last_launched_ll, moe.buffer.last_launched_backend)
# 仅在所有请求结束后，由全组按相同顺序执行 moe.destroy()
```

- 两层 (N,K) 为 (6144,7168)、(7168,3072)。路由权重为 int8/uint8 打包 FP4，形状 [本卡专家数,N,K/2]。共享权重为 E4M3FN [1,N,K]。两类 scale 都是 E8M0 [专家数,N,K/64,2]。每层首次使用需预热，换权后重新准备。
- x 为 E4M3FN [B,7168]，x_sf 为 E8M0 [B,224]，ids 为 int32 [B,8]，每行取 0 至 575 的互异逻辑专家 ID，gates 为 FP32 [B,8]。输出为 BF16 [B,7168]。所有张量位于本卡。
- 变长时全组开启 `auto_bs=True`。已有 EP 顺序的 CPU 长度列表可调用 `moe.prepare(x.shape[0], lengths=lengths)`。输入只含本卡有效行。捕图前准备计划，图内关闭 `check`，保持各 rank 调用顺序一致。
- **Decode 或混合服务** 保持 `prefill_only=False`。该规格按组内最大有效 BS 选路，符合条件且不超过 1024 时可走 LL，超过 1024 走 Wave。超过容量会分块，尾块沿用长请求路径。EP64 混合会话首次准备 LL 后的工作区曾达约 12.31 GiB，需另做整模显存预算。
- **独立 Prefill** 使用 `capacity=2048, prefill_only=True`，全部走 Wave。低显存优化针对上述 A8W4 前乘规格、EP32/64、每设备 32 个 AIC。原包 BS2048 的公共显存估算分别约 925 和 940 MiB，未计权重、外部输入、KV Cache 和图池。混合会话及容量 4096 不沿用该预算。

## 4. 验证范围

下表为原 W06 的结果。重新编译后应先检查输出与重放，再对照路径、峰值显存和性能。设备计时关闭打点，冷缓存，每块预热 10 次、采样 30 次，每次取全组最慢 rank 的内核时长，再统计 P50 和 P95。单算子时延不能替代整网吞吐。

| EP | 原 W06 验证内容 | 边界与结果 |
|---|---|---|
| 8、16 | 各 37 步动态 BS，均衡、随机、集中路由 | 覆盖 93/104、0/104、全空、1024/1025、2047/2048、0/2049 及多档等长至 4096。重放和显式补齐有效行一致 |
| 32 | BS2048 独立 Prefill，7 步变长和路由切换 | W06 P50 3395.77 µs，U89 为 3317.55 µs，W06 慢 2.36%。变长覆盖 LL 与 Wave 切换 |
| 64 | 容量 2048，双路径 BS96、384、768，各 60 点 | P50 依次为 200.14、668.37、1262.61 µs。BS96 P95 为 202.75 µs。未重跑完整动态矩阵 |
| 64 | 独立 Prefill BS2048，120 点 | P50 / P95 为 3753.16 / 3779.72 µs，未做同窗口 U89 对照 |
| 128 | **仅主机白盒，无上板结论** | 576 个逻辑专家映射为 640 个物理槽，每卡 4 或 5 个有效专家。设备资源与性能未验证 |

本版验收聚焦 A8W4。该 MLG 规格的 A8W8 有未解决的精度问题，A4W4 和整网性能尚未完成验收。首次接入建议补测本模型的真实权重、空 rank、热点路由、1024/1025 切换和超过容量的尾块。
