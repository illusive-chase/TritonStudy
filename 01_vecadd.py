from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple

import torch
import triton
import triton.language as tl
from rfstudio.engine.task import Task, TaskGroup
from torch import Tensor


@triton.jit
def add_kernel(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    output_ptr: tl.tensor,
    n_elements: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    pid = tl.program_id(axis=0)
    block_start = pid * block_size
    offsets = block_start + tl.arange(0, block_size)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

def add(x: Tensor, y: Tensor) -> Tensor:
    output = torch.empty_like(x)
    assert x.device == y.device
    if not x.is_cuda:
        return x + y
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['block_size']),)  # noqa: E731
    add_kernel[grid](x, y, output, n_elements, block_size=1024)
    return output

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(12, 28, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['triton', 'torch'],  # Possible values for `line_arg`.
        line_names=['Triton', 'Torch'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='vector-add-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    )
)
def benchmark(size: int, provider: Literal['torch', 'triton']) -> Tuple[float, float, float]:
    x = torch.rand(size, device='cuda:0', dtype=torch.float32)
    y = torch.rand(size, device='cuda:0', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    elif provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    else:
        raise ValueError(provider)
    gbps = lambda ms: 3 * x.numel() * x.element_size() / ms * 1e-6  # noqa: E731
    return gbps(ms), gbps(max_ms), gbps(min_ms)


@dataclass
class TestAcc(Task):

    def run(self) -> None:
        size = 98432
        x = torch.rand(size, device=self.device)
        y = torch.rand(size, device=self.device)
        output_torch = x + y
        output_triton = add(x, y)
        assert (output_torch == output_triton).all()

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
