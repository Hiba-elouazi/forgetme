"""Models, training loop and model cache. Owner: Hiba."""

from forgetme.models.cnn import SmallCNN
from forgetme.models.logreg import LogReg


def build_model(arch: str):
    if arch == "cnn_small":
        return SmallCNN()
    if arch == "logreg":
        return LogReg()
    raise ValueError(f"Unknown architecture: {arch}")


__all__ = ["SmallCNN", "LogReg", "build_model"]
