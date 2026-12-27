# Note that this files starts with a '_' so that it's always on top of the order
# of loadings (preventing circular imports)

import inspect
from contextlib import contextmanager


class NeuroKitWarning(RuntimeWarning):
    """Category for runtime warnings that occur within the NeuroKit library."""


# Packages whose install name differs from their import name
_INSTALL_NAMES = {"cv2": "opencv-python", "PIL": "pillow", "PyEMD": "EMD-signal"}


@contextmanager
def _optional_import():
    """Tell the user which package to install if an import within this context fails."""
    try:
        yield
    except ModuleNotFoundError as e:
        # The first public function in the call stack
        function = next(f.function for f in inspect.stack() if not f.function.startswith("_"))
        package = e.name.split(".")[0]
        package = _INSTALL_NAMES.get(package, package)
        raise ImportError(
            f"NeuroKit error: {function}(): the '{package}' package is required. "
            f"Please install it first (`pip install {package}`)."
        ) from e
