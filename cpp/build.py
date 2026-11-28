"""
build.py : compile the fast libraries next to this file.

    python cpp/build.py            # the CPU library for this machine
    python cpp/build.py --all      # the CPU library for Windows, Linux and macOS (needs zig)
    python cpp/build.py --cuda     # the GPU library (needs the CUDA toolkit; Windows also needs Visual Studio)

WHY     The folder ships these libraries already built, so nobody has to compile anything.
        This script is how they were made, and how to remake them.
OUTPUT  fastgeom-<system>-<cpu>.dll / .so / .dylib     CPU, no dependencies
        fastgeom_cuda-<system>-<cpu>.dll / .so         GPU, needs only the NVIDIA driver

The pipeline runs without any of them too (NumPy engine), so a failed build is reported, not fatal.
"""
import glob
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "fastgeom.cpp")
CUDA_SRC = os.path.join(HERE, "fastgeom_cuda.cu")
EXT = {"windows": ".dll", "linux": ".so", "macos": ".dylib"}

# every system the CPU library is shipped for: (system, cpu) -> zig target
TARGETS = {("windows", "x86_64"): "x86_64-windows-gnu",
           ("linux", "x86_64"): "x86_64-linux-gnu.2.17",       # glibc 2.17: runs on any Linux since 2014
           ("linux", "aarch64"): "aarch64-linux-gnu.2.17",
           ("macos", "x86_64"): "x86_64-macos",
           ("macos", "aarch64"): "aarch64-macos"}


def this_machine():
    """(system, cpu) in the names used for the library files."""
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    cpu = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    return system, cpu


def lib_name(system, cpu, stem="fastgeom"):
    return f"{stem}-{system}-{cpu}{EXT[system]}"


def attempt(cmd, out, shell=False):
    print("building", os.path.basename(out), "with", os.path.basename(cmd[0]) if not shell else "cmd", "...")
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, shell=shell)
    if run.returncode == 0 and os.path.exists(out):
        print(f"  built ({os.path.getsize(out) // 1024} KB)")
        return True
    print("  failed:", (run.stderr or run.stdout).strip().splitlines()[-3:] or "no output")
    return False


def vcvars():
    found = glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat")
    return found[0] if found else None


def build_cpu(system, cpu):
    out = os.path.join(HERE, lib_name(system, cpu))
    native = (system, cpu) == this_machine()
    if shutil.which("zig") and (system, cpu) in TARGETS:      # one self-contained compiler; also cross-compiles
        if attempt(["zig", "c++", "-O3", "-std=c++17", "-shared", "-target", TARGETS[(system, cpu)], "-o", out, SRC], out):
            return True
    if not native:
        return False                                          # only zig can build for another system
    for cxx in ("g++", "clang++"):
        if shutil.which(cxx) and attempt([cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-o", out, SRC], out):
            return True
    if system == "windows" and vcvars():                      # Visual Studio Build Tools
        return attempt(f'"{vcvars()}" >nul && cl /nologo /O2 /EHsc /MT /std:c++17 /LD "{SRC}" /Fe"{out}" /Fo"{HERE}\\\\"',
                       out, shell=True)
    return False


def find_nvcc():
    """The OLDEST installed toolkit: its library asks the least of the user's driver."""
    if shutil.which("nvcc"):
        return shutil.which("nvcc")
    found = sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe"),
                   key=lambda p: [int(x) for x in p.split("\\v")[-1].split("\\")[0].split(".")])
    return found[0] if found else None


def build_cuda():
    system, cpu = this_machine()
    out = os.path.join(HERE, lib_name(system, cpu, "fastgeom_cuda"))
    nvcc = find_nvcc()
    if not nvcc:
        print("no CUDA toolkit (nvcc) found; the GPU library is not rebuilt")
        return False
    # -cudart static : the CUDA runtime goes INTO the library, so the user needs only the driver
    # -arch=sm_50    : code for every card since 2014; newer cards re-tune it at load time
    flags = ["-O3", "-shared", "-cudart", "static", "-arch=sm_50", "-Wno-deprecated-gpu-targets", "-o", out, CUDA_SRC]
    if system == "windows":
        if not vcvars():
            print("nvcc on Windows needs Visual Studio Build Tools; not found")
            return False
        line = " ".join(f'"{x}"' for x in [nvcc, *flags, "-allow-unsupported-compiler", "-Xcompiler", "/MT"])
        ok = attempt(f'"{vcvars()}" >nul && {line}', out, shell=True)
        for junk in glob.glob(os.path.join(HERE, "fastgeom_cuda-*.lib")) + glob.glob(os.path.join(HERE, "fastgeom_cuda-*.exp")):
            os.remove(junk)                                   # linker by-products nobody needs
        return ok
    return attempt([nvcc, *flags, "-Xcompiler", "-fPIC"], out)


def main():
    if "--cuda" in sys.argv:
        return 0 if build_cuda() else 1
    targets = list(TARGETS) if "--all" in sys.argv else [this_machine()]
    done = [build_cpu(*target) for target in targets]
    if not any(done):
        print("no C++ compiler worked; the pipeline will use the GPU or NumPy engine")
    return 0 if all(done) else 1


if __name__ == "__main__":
    sys.exit(main())
