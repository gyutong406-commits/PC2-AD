from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

import torch


EXPECTED = {
    "python": "3.8.20",
    "torch": "2.0.1",
    "torch_cuda": "11.8",
    "torchvision": "0.15.2",
    "torchaudio": "2.0.2",
    "open3d": "0.18.0",
}

MODULES = [
    "torch",
    "torchvision",
    "torchaudio",
    "numpy",
    "scipy",
    "sklearn",
    "h5py",
    "open3d",
    "pandas",
    "yaml",
    "einops",
    "chamfer_3D",
    "pointops_cuda",
]


def version_of(module_name: str) -> str:
    module = importlib.import_module(module_name)
    return str(getattr(module, "__version__", "installed"))


def check_equal(name: str, actual: str, expected: str) -> bool:
    passed = actual == expected
    status = "PASS" if passed else "FAIL"
    print(f"{name}: {status} actual={actual} expected={expected}")
    return passed


def main() -> int:
    print("===== gradpu118fix verification =====")
    print(f"python_executable={sys.executable}")
    print(f"platform={platform.platform()}")
    print(f"torch_file={Path(torch.__file__).resolve()}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"gpu_count={torch.cuda.device_count()}")

    results = [
        check_equal(
            "python",
            ".".join(map(str, sys.version_info[:3])),
            EXPECTED["python"],
        ),
        check_equal("torch", torch.__version__, EXPECTED["torch"]),
        check_equal(
            "torch_cuda",
            str(torch.version.cuda),
            EXPECTED["torch_cuda"],
        ),
    ]

    for module_name in MODULES:
        try:
            module = importlib.import_module(module_name)
            location = getattr(module, "__file__", None)
            print(
                f"import:{module_name}: PASS "
                f"version={getattr(module, '__version__', 'installed')} "
                f"path={location}"
            )
        except Exception as exc:
            print(f"import:{module_name}: FAIL error={exc!r}")
            results.append(False)

    for module_name, expected_key in [
        ("torchvision", "torchvision"),
        ("torchaudio", "torchaudio"),
        ("open3d", "open3d"),
    ]:
        try:
            results.append(
                check_equal(
                    module_name,
                    version_of(module_name),
                    EXPECTED[expected_key],
                )
            )
        except Exception as exc:
            print(f"{module_name}: FAIL error={exc!r}")
            results.append(False)

    if torch.cuda.is_available():
        tensor = torch.randn(32, 3, device="cuda")
        print(f"cuda_tensor_test=PASS shape={tuple(tensor.shape)}")
    else:
        print("cuda_tensor_test=FAIL")
        results.append(False)

    try:
        import chamfer_3D  # noqa: F401
        import pointops_cuda  # noqa: F401

        print("custom_extensions=PASS")
    except Exception as exc:
        print(f"custom_extensions=FAIL error={exc!r}")
        results.append(False)

    status = all(results)
    print(f"FINAL_STATUS={'PASS' if status else 'FAIL'}")
    return 0 if status else 1


if __name__ == "__main__":
    raise SystemExit(main())
