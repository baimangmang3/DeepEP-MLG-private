"""W06 release checks. Static mode needs only the Python standard library."""

import argparse
import base64
import csv
import hashlib
import inspect
import io
import json
import os
import platform
import sys
import zipfile
from pathlib import Path

kit = Path(__file__).resolve().parent
refs = json.loads((kit / "pins.json").read_text())
ref = json.loads((kit / "reference.json").read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def framework():
    check(
        platform.system() == "Linux"
        and platform.machine() == "aarch64"
        and sys.implementation.name == "cpython"
        and sys.version_info[:2] == (3, 12),
        "Need CPython 3.12 on Linux aarch64",
    )
    import torch
    import torch_npu

    v = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "torch_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    }
    print("Environment:", sys.executable, v, flush=True)
    for k in ("torch", "torch_npu"):
        check(v[k].split("+")[0] == "2.13.0", "Expected " + k + " 2.13.0")
    check(v["torch_cxx11_abi"], "Expected CXX11 ABI=1 like W06")
    return v


def preflight():
    framework()
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    for name in ("compiler/version.info", "include/acl/acl.h", "tools/bisheng_compiler/bin/bisheng"):
        check((cann / name).is_file(), "Missing CANN file " + name)
    vers = dict(
        line.split("=", 1)
        for line in (cann / "compiler/version.info").read_text().splitlines()
        if "=" in line
    )
    check(
        vers.get("Version") == "9.3.0",
        "W06 reference toolkit is CANN 9.3.0, found " + str(vers.get("Version")),
    )
    print("CANN", vers["Version"], vers.get("timestamp"), flush=True)


def static(wheel, src=None):
    check(wheel.name == "ascend_deepep-0.1.0.dev5-cp312-cp312-linux_aarch64.whl", "Unexpected wheel filename")
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        check(z.testzip() is None and len(names) == len(z.namelist()), "Damaged or duplicate ZIP entries")
        (record,) = [k for k in names if k.endswith(".dist-info/RECORD")]
        seen = set()
        for k, d, n in csv.reader(io.StringIO(z.read(record).decode())):
            check(k not in seen, k)
            seen.add(k)
            if k == record:
                continue
            data = z.read(k)
            check(
                len(data) == int(n)
                and d
                == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="),
                "RECORD mismatch " + k,
            )
        check(seen == names, "Incomplete wheel RECORD")
        cfg = json.loads(z.read("deep_ep/_build_info.json"))
        m = cfg["megamoe"]
        check(
            cfg["arch"] == "Ascend950"
            and cfg["machine"] == "aarch64"
            and cfg["build_type"] == "Release"
            and cfg["cann"]["version"] == "9.3.0",
            "Wrong build target",
        )
        check(
            m["enabled"]
            and not m["timer"]
            and not cfg["dispatch_jit_enabled"]
            and not cfg["ep_gmm_fused"]["enabled"]
            and m["bf16_forward_schedule"] == "0",
            "Wrong AOT flags",
        )
        check(
            m["catlass"] == refs["catlass"]
            and cfg["shmem"]["revision"] == refs["shmem"]
            and cfg["shmem"]["metadata_mode"] == "fixed",
            "Dependencies do not match W06",
        )
        check(
            cfg["direct"]["torch_cxx11_abi"]
            and all(
                m[k] == cfg["direct"][k] and m[k].split("+")[0] == "2.13.0" for k in ("torch", "torch_npu")
            ),
            "Wrong Torch stack",
        )
        for name in (
            "libshmem.so",
            "libshmem_utils.so",
            "aclshmem_bootstrap_uid.so",
            "aclshmem_bootstrap_config_store.so",
        ):
            check(
                sha(z.read("deep_ep/.libs/" + name)) == cfg["shmem_runtime"][name],
                "SHMEM digest mismatch " + name,
            )
        kernel = "deep_ep_experimental/megamoe/libmegamoe_kernel.so"
        for lib in (
            kernel,
            "deep_ep/libdeepep_kernels.so",
            "deep_ep/libdeepep_clos_kernels.so",
            "deep_ep/libdeepep_instances.so",
            *[
                x + ".cpython-312-aarch64-linux-gnu.so"
                for x in ("deep_ep/_C", "deep_ep/_clos_C", "deep_ep_experimental/megamoe/_C")
            ],
        ):
            check(z.read(lib).startswith(b"\x7fELF"), lib)
        mods = {
            k: sha(z.read(k))
            for k in names
            if k.startswith("deep_ep_experimental/megamoe/") and k.endswith(".py")
        }
        check(mods == ref["python_modules"], "MLG Python sources differ from validated W06")
        kh = sha(z.read(kernel))
        print("MegaMoE kernel SHA256", kh, "reference match:", kh == ref["kernel_sha256"])
        print("wheel SHA256", sha(wheel.read_bytes()))
        if src:
            import subprocess

            check(
                subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
                == subprocess.check_output(["git", "-C", str(kit), "rev-parse", "HEAD"], text=True).strip(),
                "Source HEAD mismatch",
            )
            subprocess.run(
                ["git", "-C", str(src), "diff", "--exit-code", "HEAD", "--ignore-submodules=all"], check=True
            )
            sys.path.insert(0, str(src.resolve()))
            import build_support

            check(
                cfg["source_sha256"] == build_support.source_fingerprint(deepjit=True),
                "Fresh build source fingerprint mismatch",
            )
            sys.path.pop(0)
        print("W06 static checks passed", flush=True)
        return cfg


def smoke(cfg, site):
    sys.path.insert(0, str(site))
    v = framework()
    check(all(v[k] == cfg["direct"][k] for k in v), "Build and load environments differ")
    import deep_ep
    from deep_ep_experimental.megamoe import api
    from deep_ep_experimental.megamoe import mlg_inference as m

    ext = api._extension()
    for module in (deep_ep, api, m, ext):
        check(
            Path(module.__file__).resolve().is_relative_to(site),
            "Imported another build: " + str(module.__file__),
        )
    params = inspect.signature(m.MlgInference).parameters
    check({"auto_bs", "prefill_only", "capacity"} <= set(params), "MLG entry point missing")
    for ep in (8, 16, 32, 64, 128):
        layout = m.ExpertLayout(ep, 576)
        ids = layout.physical_ids()
        check(
            len(ids) == len(set(ids)) == 576 and min(ids) >= 0 and max(ids) < layout.physical_experts,
            "expert layout",
        )
        for lens in (
            [0] * ep,
            [96] * ep,
            [93, 104] + [96] * (ep - 2),
            [0, 1, 1024, 1025, 2047, 2048, 2049, 4096] * (ep // 8),
        ):
            plans = [m._plan(None, lens, i, 2048, 576, 8) for i in range(ep)]
            check(len({tuple(t[0] for t in q.chunks) for q in plans}) == 1, "chunk schedule")
            check(
                all(
                    q.total == max(lens) and sum(t[1] for t in q.chunks) == lens[i]
                    for i, q in enumerate(plans)
                ),
                "valid BS",
            )
    print("W06 import and host plans passed. No NPU forward tested.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path, nargs="?")
    p.add_argument("--src", type=Path)
    p.add_argument("--site", type=Path)
    a = p.parse_args()
    if a.wheel is None:
        preflight()
    else:
        cfg = static(a.wheel, a.src)
        if a.site:
            smoke(cfg, a.site.resolve())
