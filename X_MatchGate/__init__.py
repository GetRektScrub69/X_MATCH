from .core import XMatchGate

__all__ = ["XMatchGate", "TorchXMatchGate", "TritonXMatchGate"]
__version__ = "0.1.0"

# Lazy/optional GPU imports so CPU-only users never hit ImportError
try:
    from .torch_gate import TorchXMatchGate
except ImportError:
    TorchXMatchGate = None  # type: ignore

try:
    from .triton_gate import TritonXMatchGate
except ImportError:
    TritonXMatchGate = None  # type: ignore
