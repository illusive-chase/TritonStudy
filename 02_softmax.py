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
def naive_softmax(x: Tensor) -> Tensor:
    x = x - x.max(-1, keepdim=True).values # [N, M]
    weights = x.exp() # [N, M]
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)

@triton.jit
def softmax_kernel(
    x_ptr: tl.tensor,
    output_ptr: tl.tensor,
    n_cols: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    rid = tl.program_id(0)
    offsets = tl.arange(0, block_size)
    mask = offsets < n_cols
    block_offsets = rid * n_cols + offsets
    x = tl.load(x_ptr + block_offsets, mask=mask, other=-torch.inf)
    x_norm = x - tl.max(x, axis=0)
    weights = tl.exp(x_norm)
    weight_sum = tl.sum(weights, axis=0)
    tl.store(output_ptr + block_offsets, weights / weight_sum, mask=mask)

def softmax(x: Tensor) -> Tensor:
    assert x.is_cuda
    assert x.is_contiguous()
    output = torch.empty_like(x)
    n_cols_padded = triton.next_power_of_2(output.shape[1])
    softmax_kernel[(output.shape[0], 1)](
        x,
        output,
        n_cols=output.shape[1],
        block_size=n_cols_padded,
    )
    return output

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(6, 12, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['triton', 'torch', 'naive'],  # Possible values for `line_arg`.
        line_names=['Triton', 'Torch', 'Naive'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-'), ('orange', '-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='softmax-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    )
)
def benchmark(size: int, provider: Literal['torch', 'triton', 'naive']) -> Tuple[float, float, float]:
    x = torch.rand(size, size, device='cuda:0', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x.softmax(-1), quantiles=quantiles)
    elif provider == 'naive':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_softmax(x), quantiles=quantiles)
    elif provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: softmax(x), quantiles=quantiles)
    else:
        raise ValueError(provider)
    gbps = lambda ms: 2 * x.numel() * x.element_size() / ms * 1e-6  # noqa: E731
    return gbps(ms), gbps(max_ms), gbps(min_ms)


@dataclass
class TestAcc(Task):

    def run(self) -> None:
        size = 261
        x = torch.rand(size, size, device=self.device)
        output_torch = x.softmax(-1)
        output_naive = naive_softmax(x)
        output_triton = softmax(x)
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
