"""
Monkey-patch torch.load to default weights_only=False.
PyTorch 2.6+ changed the default to True, breaking RVC and fairseq.
"""
import builtins

_original_import = builtins.__import__
_patched = False

def _patching_import(name, *args, **kwargs):
    global _patched
    module = _original_import(name, *args, **kwargs)
    if name == "torch" and not _patched:
        _patched = True
        _orig_load = module.load
        def _safe_load(*a, **kw):
            if "weights_only" not in kw:
                kw["weights_only"] = False
            return _orig_load(*a, **kw)
        module.load = _safe_load
    return module

builtins.__import__ = _patching_import
