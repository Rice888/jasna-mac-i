# Intel Mac (x86_64) — experimental CPU mode

This is a separate, CPU-only compatibility path for Intel Macs. It does **not**
add Metal/MPS support, and it does not make an AMD eGPU usable by PyTorch.

## Why this is a separate install

The Apple Silicon port depends on recent PyTorch and custom Metal shaders. Intel
macOS has no PyTorch MPS backend. The last upstream PyTorch release published
for macOS x86_64 is 2.2.2; PyTorch 2.3.0 dropped Intel macOS wheels. The matching
TorchVision release is 0.17.2. These versions do publish CPython 3.12 x86_64
wheels, so this profile intentionally uses Python 3.12 and pins that pair.

References:
- https://github.com/pytorch/pytorch/issues/127870
- https://pypi.org/project/torch/2.2.2/
- https://pypi.org/project/torchvision/0.17.2/

## Install from source

On an Intel Mac, use an x86_64 Python 3.12 environment:

```bash
uname -m
# Expected: x86_64

brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[mac-intel,dev]"
```

Do not install the `[mac]` extra on Intel: it asks for current PyTorch versions
that do not provide Intel macOS wheels and enables MPS-only code.

## Verify the environment

```bash
python - <<'PY'
import platform
import torch
import torchvision
from jasna.accelerator import default_device, kernel_backend

print("machine:", platform.machine())
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
print("Jasna default device:", default_device())
print("CPU kernel backend:", kernel_backend("cpu"))
assert platform.machine() == "x86_64"
assert default_device() == "cpu"
PY

ffmpeg -version
jasna --help
```

## Current scope and limitations

- The application can use Jasna's existing PyTorch CPU fallback. Expect inference
  to be substantially slower than on an Apple Silicon MPS or supported NVIDIA/AMD
  ROCm system; video resolution and clip length may need to be reduced.
- This profile does not include the Apple MPS Metal kernels, Kukkiri LTX-2.5
  acceleration, VideoToolbox GPU acceleration, or RF-DETR's newer dependency
  stack. Use a CPU-compatible detector/model option such as YOLO where exposed
  by the UI/CLI.
- An RX 6900 XT does not become a PyTorch GPU on macOS through this profile.
  ROCm is not a macOS backend, and PyTorch's MPS backend is not available on
  Intel Macs. The card may be visible to macOS for display, but Jasna's PyTorch
  compute path remains CPU.
- The existing standalone DMG builder is Apple-Silicon-oriented. This first
  compatibility stage is source/venv only; do not distribute its ARM64 DMG as
  an Intel installer.

## Build the development app

After the source environment has passed the checks above:

```bash
python scripts/build_macos_app.py
open Jasna.app
```

The launcher is compiled on the current host against the active Python
framework, so an Intel-host build should produce an x86_64 launcher. Confirm
with:

```bash
file Jasna.app/Contents/MacOS/Jasna
```

This is an experimental compatibility target, not a claim that every model or
the full GUI workflow has been validated on Intel hardware. Report failures
with the command output and the log at `.jasna_config/jasna-app.log`.
