"""Read a pickle that holds only NumPy arrays and plain containers; anything else in the file is refused."""

import pickle

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
           ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer")}


class _Arrays(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"Refused in a data file: {module}.{name}")
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as stream:
        return _Arrays(stream).load()
