"""Optional native acceleration; browser builds use the same Python kernels."""

import sys


def is_lite() -> bool:
    return sys.platform == "emscripten"


try:
    if is_lite():
        numba = None
    else:
        import numba
except ImportError:
    numba = None


def njit(*args, **kwargs):
    if numba is not None:
        return numba.njit(*args, **kwargs)
    if args and callable(args[0]):
        return args[0]
    return lambda function: function
