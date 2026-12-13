"""Small NumPy inference adapter for the operations used by catanBot's policies."""
import sys
import types
import random
import numpy as np

class Tensor(np.ndarray):
    def __new__(cls, data, dtype=None):
        a = np.asarray(data, dtype=dtype)
        if dtype is None and a.dtype.kind == "f":
            a = a.astype(np.float32, copy=False)
        return a.view(cls)
    def float(self): return self.astype(np.float32)
    def unsqueeze(self, dim): return np.expand_dims(self, dim).view(Tensor)
    def unflatten(self, dim, shape):
        d = dim % self.ndim
        return self.reshape((*self.shape[:d], *shape, *self.shape[d + 1:]))
    def split(self, sizes, dim=0):
        return [x.view(Tensor) for x in np.split(self, np.cumsum(sizes)[:-1], axis=dim)]
    def sum(self, dim=None, keepdim=False, **kwargs):
        if "axis" in kwargs: dim = kwargs.pop("axis")
        if "keepdims" in kwargs: keepdim = kwargs.pop("keepdims")
        return super().sum(axis=dim, keepdims=keepdim, **kwargs)
    def mean(self, dim=None, **kwargs):
        if "axis" in kwargs: dim = kwargs.pop("axis")
        return super().mean(axis=dim, **kwargs)
    def tanh(self): return np.tanh(self)
    def expand(self, *dims): return np.broadcast_to(self, dims).view(Tensor)
    def gather(self, dim, indices): return np.take_along_axis(self, indices, axis=dim).view(Tensor)
    def masked_fill(self, mask, value): return Tensor(np.where(mask, value, self))
    def clamp(self, a, b): return np.clip(self, a, b)

class Module:
    training = False
    def __call__(self, *args, **kwargs): return self.forward(*args, **kwargs)
    def register_buffer(self, name, value, persistent=True): setattr(self, name, value)
    def load_state_dict(self, state):
        seen = set()
        def check(obj, path=""):
            for name, current in vars(obj).items():
                key = f"{path}.{name}" if path else name
                if isinstance(current, Module):
                    check(current, key)
                elif isinstance(current, Tensor) and name != "adjacency":
                    if key not in state or state[key].shape != current.shape:
                        raise ValueError(f"Checkpoint tensor mismatch: {key}")
                    if not np.isfinite(state[key]).all():
                        raise ValueError(f"Nonfinite tensor: {key}")
                    setattr(obj, name, state[key])
                    seen.add(key)
        check(self)
        if set(state) != seen:
            raise ValueError("Checkpoint has unsupported tensors")

class Linear(Module):
    def __init__(self, a, b):
        self.weight = Tensor(np.zeros((b, a), dtype=np.float32))
        self.bias = Tensor(np.zeros(b, dtype=np.float32))
    def forward(self, x): return x @ self.weight.T + self.bias

class Embedding(Module):
    def __init__(self, a, b): self.weight = Tensor(np.zeros((a, b), dtype=np.float32))
    def forward(self, i): return self.weight[i]

class Tanh(Module):
    def forward(self, x): return np.tanh(x)

class SiLU(Module):
    def forward(self, x): return x / (1 + np.exp(-np.clip(x, -80, 80)))

class ModuleList(Module):
    def __init__(self, modules):
        for i, module in enumerate(modules): setattr(self, str(i), module)
    def __iter__(self): return iter(vars(self).values())

class Sequential(ModuleList):
    def __init__(self, *modules): super().__init__(modules)
    def forward(self, x):
        for module in self: x = module(x)
        return x

class Categorical:
    def __init__(self, *, logits, **unused):
        z = logits - np.max(logits, axis=-1, keepdims=True)
        self.logits = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        self.probs = np.exp(self.logits)

def pad(x, widths):
    if widths != (0, 0, 1, 0): raise ValueError("Unsupported padding")
    return np.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 0), (0, 0)]).view(Tensor)

class Generator:
    def manual_seed(self, seed):
        self.random = random.Random(seed)
        return self

def multinomial(probs, n, *, generator):
    if n != 1: raise ValueError("Only one sample is supported")
    return Tensor(generator.random.choices(range(len(probs)), weights=probs, k=1), np.int64)

def install():
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    for cls in (Module, Linear, Embedding, Tanh, SiLU, ModuleList, Sequential):
        setattr(nn, cls.__name__, cls)
    nn.functional = types.SimpleNamespace(pad=pad)
    distributions = types.ModuleType("torch.distributions")
    distributions.Categorical = Categorical
    torch.nn, torch.distributions = nn, distributions
    torch.Tensor, torch.tensor = Tensor, Tensor
    torch.float32, torch.long, torch.inf = np.float32, np.int64, np.inf
    torch.tanh, torch.Generator, torch.multinomial = np.tanh, Generator, multinomial
    torch.no_grad = lambda: lambda fn: fn
    torch.ones = lambda *shape, dtype=np.float32: Tensor(np.ones(shape, dtype=dtype))
    torch.zeros = lambda *shape, dtype=np.float32: Tensor(np.zeros(shape, dtype=dtype))
    torch.cat = lambda values, dim=0: Tensor(np.concatenate(tuple(values), axis=dim))
    torch.stack = lambda values: Tensor(np.stack(tuple(values)))
    sys.modules.update({"torch": torch, "torch.nn": nn, "torch.distributions": distributions})
