"""Identity-keyed RNG hook for ported observation helpers (SIM-006, TST-361)."""

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from jsbsim_torch.sim import CounterRandom

_CONTEXT = ContextVar("jsblab_observation_sampling", default=None)


@contextmanager
def sampling_scope(env, stream=0, env_ids=None):
    token = _CONTEXT.set((env, stream, env_ids))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def uniform(shape, *, device=None, dtype=torch.float32, generator=None, stream=0):
    return _draw(shape, device=device, dtype=dtype, generator=generator, stream=stream)


def normal_like(data, stream=0):
    return _draw(
        tuple(data.shape),
        device=data.device,
        dtype=data.dtype,
        normal=True,
        stream=stream,
    )


def uniform_like(data, stream=0):
    return _draw(tuple(data.shape), device=data.device, dtype=data.dtype, stream=stream)


def randint(low, high, shape, *, dtype=torch.long, device=None, generator=None):
    if _CONTEXT.get() is None:
        return torch.randint(
            low, high, shape, dtype=dtype, device=device, generator=generator
        )
    values = uniform(shape, device=device, generator=generator, stream=101)
    return (values * (high - low)).floor().to(dtype) + low


@contextmanager
def sampling_stream(offset):
    context = _CONTEXT.get()
    if context is None:
        yield
    else:
        env, stream, ids = context
        with sampling_scope(env, stream + offset, ids):
            yield


@contextmanager
def sampling_rows(ids):
    context = _CONTEXT.get()
    if context is None:
        yield
    else:
        env, stream, _ = context
        with sampling_scope(env, stream, ids):
            yield


def _draw(
    shape, *, device=None, dtype=torch.float32, generator=None, stream=0, normal=False
):
    if isinstance(shape, int):
        shape = (shape,)
    context = _CONTEXT.get()
    if context is None:
        sample = torch.randn if normal else torch.rand
        return sample(shape, dtype=dtype, device=device, generator=generator)
    env, scope_stream, ids = context
    if shape[0] == env.num_envs:
        ids = env.sim.env_indices()
    elif ids is None or ids.numel() != shape[0]:
        if shape[0] == 1:
            ids = env.sim.env_indices()[:1]
        else:
            raise ValueError(
                "A keyed random sample must identify its environment rows."
            )
    random = CounterRandom(env.runtime.random.seed, env.runtime.random.identities[ids])
    sample = random.normal if normal else random.uniform
    return sample(
        env.sim.physics_steps[ids],
        math.prod(shape[1:]),
        stream=(scope_stream + stream) % (1 << 32),
        dtype=dtype,
        episode=env.runtime.episodes[ids],
    ).reshape(shape)
