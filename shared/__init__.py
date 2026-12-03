"""Legacy import-name compatibility: pre-trained checkpoints were pickled
under flat top-level names (e.g. Algorithms.lof.TsadLof) by the original
RAMSeS codebase; torch.load's unpickler resolves classes by literal module
path, so a sys.meta_path finder lazily aliases those names to their new
shared.* homes.
"""
import sys as _sys
import importlib as _importlib
import importlib.abc as _importlib_abc
import importlib.util as _importlib_util

_LEGACY_TO_NEW = {
    "Algorithms": "shared.algorithms",
    "Utils": "shared.utils",
    "Datasets": "shared.datasets",
    "Loaders": "shared.loaders",
    "Model_Training": "shared.model_training",
    "Model_Selection": "shared.model_selection",
}


class _LegacyAliasLoader(_importlib_abc.Loader):
    def __init__(self, new_name):
        self._new_name = new_name

    def create_module(self, spec):
        return _importlib.import_module(self._new_name)

    def exec_module(self, module):
        pass  # already fully executed by import_module in create_module()


class _LegacyAliasFinder(_importlib_abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        head, _, rest = fullname.partition(".")
        if head not in _LEGACY_TO_NEW:
            return None
        new_name = _LEGACY_TO_NEW[head] + (f".{rest}" if rest else "")
        return _importlib_util.spec_from_loader(fullname, _LegacyAliasLoader(new_name))


_sys.meta_path.insert(0, _LegacyAliasFinder())
