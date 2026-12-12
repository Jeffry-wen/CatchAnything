"""Enable compilation only for the native Local Tracker backend."""


def fast_compile_enabled(args):
    requested = getattr(args, "fast_compile", None)
    if args.preset == "full":
        if requested:
            raise ValueError("TensorRT and torch.compile are mutually exclusive")
        return False
    return True if requested is None else bool(requested)
