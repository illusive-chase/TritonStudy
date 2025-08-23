from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple

import torch
import triton
import triton.language as tl
from rfstudio.engine.task import Task, TaskGroup
from torch import Tensor


@torch.jit.script
def naive_matmul(x: Tensor, y: Tensor) -> Tensor:
    assert x.is_cuda and y.is_cuda and x.device == y.device
    assert x.is_contiguous() and y.is_contiguous()
    assert x.shape[1] == y.shape[0]
    M, K = x.shape
    K, N = y.shape
    output = x.new_zeros(M, N)

    block_size = 64
    for m in range(0, M, block_size):
        for n in range(0, N, block_size):
            for k in range(0, K, block_size):
                a = x[m : m+block_size, k : k+block_size]
                b = y[k : k+block_size, n : n+block_size]
                output[m : m+block_size, n : n+block_size] += a @ b
    return output

@triton.jit
def matmul_kernel(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    output_ptr: tl.tensor,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
) -> None:
    rgid = tl.program_id(0)
    cgid = tl.program_id(1)
    rbid = tl.program_id(2) // group_size
    cbid = tl.program_id(2) % group_size
    block_n = cgid * (group_size * block_size) + cbid * block_size + tl.arange(0, block_size)[None, :] # [1, b]
    block_m = rgid * (group_size * block_size) + rbid * block_size + tl.arange(0, block_size)[:, None] # [b, 1]
    accumulator = tl.zeros((block_size, block_size), dtype=tl.float32)
    for kid in tl.static_range(0, K, block_size):
        krng = tl.arange(0, block_size) + kid
        x_indices = block_m * K + krng[None, :]
        y_indices = block_n + krng[:, None] * N
        a = tl.load(x_ptr + x_indices, mask=(block_m < M) & (krng[None, :] < K), other=0.0)
        b = tl.load(y_ptr + y_indices, mask=(block_n < N) & (krng[:, None] < K), other=0.0)
        accumulator += tl.dot(a, b, allow_tf32=False)
    tl.store(output_ptr + (block_m * N + block_n), accumulator, mask=(block_m < M) & (block_n < N))

def matmul(x: Tensor, y: Tensor) -> Tensor:
    assert x.is_cuda and y.is_cuda and x.device == y.device
    assert x.is_contiguous() and y.is_contiguous()
    assert x.shape[1] == y.shape[0]
    M, K = x.shape
    K, N = y.shape
    output = x.new_empty(M, N)

    def grid(meta):
        return (
            triton.cdiv(triton.cdiv(M, meta['block_size']), meta['group_size']),
            triton.cdiv(triton.cdiv(N, meta['block_size']), meta['group_size']),
            meta['group_size'] * meta['group_size'],
        )

    matmul_kernel[grid](
        x,
        y,
        output,
        M=M,
        N=N,
        K=K,
        block_size=32,
        group_size=4,
    )
    return output

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(5, 10, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['triton', 'torch', 'naive'],  # Possible values for `line_arg`.
        line_names=['Triton', 'Torch', 'Naive'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-'), ('orange', '-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='matmul-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    )
)
def benchmark(size: int, provider: Literal['torch', 'triton', 'naive']) -> Tuple[float, float, float]:
    M = size + 13
    N = size * 2 + 19
    K = size * 2 + 1
    x = torch.rand(M, K, device='cuda:0', dtype=torch.float32)
    y = torch.rand(K, N, device='cuda:0', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x @ y, quantiles=quantiles)
    elif provider == 'naive':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_matmul(x, y), quantiles=quantiles)
    elif provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: matmul(x, y), quantiles=quantiles)
    else:
        raise ValueError(provider)

    gbps = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)  # noqa: E731
    return gbps(ms), gbps(max_ms), gbps(min_ms)


@dataclass
class TestAcc(Task):

    M: int = 261
    K: int = 234
    N: int = 539
    debug: bool = False

    def run(self) -> None:
        if self.debug:
            x = torch.randint(low=0, high=5, size=(3, 4), device=self.device).float()
            y = torch.randint(low=0, high=5, size=(4, 5), device=self.device).float()
        else:
            x = torch.rand(self.M, self.K, device=self.device, dtype=torch.float32)
            y = torch.rand(self.K, self.N, device=self.device, dtype=torch.float32)
        output_torch = x @ y
        output_naive = naive_matmul(x, y)
        output_triton = matmul(x, y)
        assert output_torch.allclose(output_naive)
        assert output_torch.allclose(output_triton)

@dataclass
class TestEff(Task):

    output: Path = Path('temp')

    def run(self) -> None:
        self.output.mkdir(exist_ok=True, parents=True)
        benchmark.run(print_data=True, save_path=str(self.output))

if __name__ == '__main__':
    TaskGroup(
        acc=TestAcc(cuda=0, seed=0),
        eff=TestEff(cuda=0, seed=0),
    ).run()
