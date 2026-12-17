"""Build the pinned Nemotron OCR C++/CUDA operations in a local cache."""

import os
from pathlib import Path
import shutil
import sys

import torch
from torch.utils.cpp_extension import load


def load_extension(package: Path, revision: str) -> None:
    name = "nemotron_ocr_cpp._nemotron_ocr_cpp"
    if name in sys.modules:
        return
    build = Path(__file__).resolve().parents[1] / ".cache" / "nemotron" / revision[:12] / torch.__version__
    build.mkdir(parents=True, exist_ok=True)
    cpp = package / "cpp"
    cxx_flags = ["-O3", "-fopenmp", "-DOMP_NESTED=true", "-mavx2"]
    cuda_flags = ["-O3"]
    if os.name == "nt":
        # MSVC rejects two narrowing conversions. Only edit the build copy.
        if not (build / "cpp").exists():
            shutil.copytree(cpp, build / "cpp")
        cpp = build / "cpp"
        for filename, old, new in [
            ("graph_detection/encode_util.h", "float{k} / float{leftover}",
             "static_cast<float>(k) / static_cast<float>(leftover)"),
            ("geometry_api/calc_poly_min_rrect.cpp", "vertices.data(), vertices.size(0)",
             "vertices.data(), static_cast<size_t>(vertices.size(0))"),
        ]:
            path = cpp / filename
            code = path.read_text(encoding="utf-8")
            if old in code:
                path.write_text(code.replace(old, new), encoding="utf-8")
        cxx_flags = ["/O2", "/bigobj", "/std:c++20", "/D_USE_MATH_DEFINES",
                     "/DNOMINMAX", "/Zc:__cplusplus", "/utf-8"]
        cuda_flags = ["-O2", "-std=c++20", "-D_USE_MATH_DEFINES", "-DNOMINMAX",
                      "-Xcompiler=/bigobj", "-Xcompiler=/Zc:__cplusplus"]
    sources = [str(p) for p in cpp.rglob("*") if p.suffix in {".cu", ".cpp"} and "tests" not in p.parts]
    sys.modules[name] = load(
        "_nemotron_ocr_cpp", sources=sources, build_directory=str(build),
        extra_include_paths=[str(cpp / "trove")], extra_cflags=cxx_flags, extra_cuda_cflags=cuda_flags,
    )
