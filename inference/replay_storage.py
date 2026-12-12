"""Original-resolution history storage for Catch-Up Replay."""


def resolve_replay_storage(dataset, requested="auto", capacity=512):
    if requested not in ("auto", "gpu", "cpu"):
        raise ValueError("Unknown replay storage: " + str(requested))
    if str(dataset).lower() == "webuot":
        if capacity != 512:
            raise ValueError(
                "WebUOT requires 512 original-resolution CPU history frames"
            )
        if requested == "gpu":
            raise ValueError("WebUOT uses CPU history; select auto or cpu")
        return "cpu"
    return "cpu" if requested == "auto" else requested


def storage_description(storage):
    return {
        "gpu": "gpu-owned-original-rgb",
        "cpu": "cpu-original-uint8-on-demand-upload",
    }[storage]
