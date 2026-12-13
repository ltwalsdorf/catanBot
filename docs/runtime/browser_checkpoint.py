"""Read portable tensor-only catanBot exports. This format does not use pickle."""
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from browser_tensor import Tensor

MAX_BYTES = 8 * 1024 * 1024
OPTIONS = ("trade_features", "road_features", "opening_features", "belief_features", "graph")

def load_model(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Checkpoint must be smaller than 8 MB")
    stream = BytesIO(data)
    with ZipFile(stream) as archive:
        entries = archive.infolist()
        if len(entries) > 300 or sum(f.file_size for f in entries) > MAX_BYTES:
            raise ValueError("Checkpoint archive exceeds supported size")
    from ppo_policy import ActorCritic
    with np.load(stream, allow_pickle=False, max_header_size=5000) as checkpoint:
        header = checkpoint["__catanbot__"]
        if header.ndim != 1 or header.size > 4096 or header.dtype != np.uint8:
            raise ValueError("Unsupported model metadata")
        flags = json.loads(header.tobytes())
        if flags.get("version") != 1 or any(type(flags.get(f, False)) != bool for f in OPTIONS):
            raise ValueError("Unsupported catanBot checkpoint")
        model = ActorCritic(**{flag: flags.get(flag, False) for flag in OPTIONS})
        if "action_reranker_inputs" in flags:
            from strategy_policy import ActionReranker
            count = flags["action_reranker_inputs"]
            if type(count) != int or not 1 <= count <= 4096 or not model.graph:
                raise ValueError("Unsupported reranker")
            model.action_reranker = ActionReranker(count)
        model.load_state_dict({k:Tensor(checkpoint[k]) for k in checkpoint.files if k != "__catanbot__"})
    return model
