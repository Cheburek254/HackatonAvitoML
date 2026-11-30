"""Masked differentiable sorting and a GPU benchmark on saved validation scores."""

from functools import lru_cache, partial
import json
from math import pi
from statistics import median
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch.nn.functional import pad

from evaluation import attach_scores
from gru_remaining import neural_ndcg
from local_hypotheses import EARLY
from training_queue import atomic_text, note


@lru_cache(maxsize=16)
def bitonic_stages(size, device):
    wires = torch.arange(size, device=device)
    stages = []
    width = 2
    while width <= size:
        stride = width // 2
        while stride:
            stages.append((wires ^ stride, ((wires & width) == 0) == ((wires & stride) == 0)))
            stride //= 2
        width *= 2
    return stages


def diffsort_ndcg(scores, target, padding, steepness=10.):
    """Relax a bitonic sorting network and transport gains through its comparators."""
    size = 1 << (scores.shape[1] - 1).bit_length()
    extra = size - scores.shape[1]
    values = pad(scores.masked_fill(padding, 0), (0, extra))
    gains = pad((torch.exp2(target) - 1).masked_fill(padding, 0), (0, extra))
    valid = pad(~padding, (0, extra))
    discount = (torch.arange(size, device=scores.device) + 2).float().log2().reciprocal()
    ideal = (gains.sort(descending=True).values * discount).sum(1)
    for partner, high in bitonic_stages(size, scores.device):
        other_valid = valid[:, partner]
        other_values = values[:, partner]
        signed_gap = torch.where(high, values - other_values, other_values - values)
        keep = (signed_gap * steepness).atan() / pi + .5
        keep = torch.where(valid == other_valid, keep, (valid == high).to(scores.dtype))
        values = torch.lerp(other_values, values, keep)
        gains = torch.lerp(gains[:, partner], gains, keep)
        valid = torch.where(high, valid | other_valid, valid & other_valid)
    dcg = (gains * discount).sum(1)
    active = ideal > 0
    return ((1 - dcg / ideal.clamp_min(1)) * active).sum() / active.sum().clamp_min(1)


def candidates():
    return {**{f"neural-ndcg-t{temperature}-s{steps}": partial(neural_ndcg, temperature=temperature, steps=steps)
               for temperature in (1., .25) for steps in (10, 30)}, "diffsort": diffsort_ndcg}


def benchmark(args):
    from accelerator import select_gpu
    from v4_followup import labels_and_blend

    select_gpu(args.gpu)
    label = labels_and_blend(args.data, args.reference).select("feed_id", "item_id", "timestamp", "target")
    scores = pl.read_parquet(args.previous/"val_predictions.parquet")
    slates = (attach_scores(label, scores).filter(EARLY).sort(["feed_id", "item_id"])
              .group_by("feed_id", maintain_order=True).agg("score", "target")
              .with_columns(pl.col("score").list.len().alias("length")))
    results = {name: [] for name in candidates()}
    for length in (16, 66, 299):
        sampled = slates.filter(pl.col("target").list.sum() > 0).sort(
            (pl.col("length").cast(pl.Int64) - length).abs(), "feed_id").head(16)
        width = max(length, sampled["length"].max())
        predictions = torch.zeros((len(sampled), width), device="cuda")
        relevance = torch.zeros_like(predictions)
        lengths = torch.as_tensor(sampled["length"].cast(pl.Int64).to_numpy().copy(), device="cuda")
        padding = torch.arange(width, device="cuda")[None, :] >= lengths[:, None]
        for i, (values, targets) in enumerate(sampled.select("score", "target").iter_rows()):
            predictions[i, :len(values)] = torch.tensor(values, device="cuda")
            relevance[i, :len(targets)] = torch.tensor(targets, device="cuda")
        predictions = predictions.masked_fill(padding, 0).requires_grad_()
        label_order = relevance.argsort(dim=1, stable=True)
        descending = predictions.detach().masked_fill(padding, -torch.inf).gather(1, label_order)
        ranks = label_order.gather(1, descending.argsort(dim=1, descending=True, stable=True))
        discounts = (torch.arange(width, device="cuda") + 2).float().log2().reciprocal()
        exact = ((relevance.gather(1, ranks) * discounts).sum(1) /
                 (relevance.sort(dim=1, descending=True).values * discounts).sum(1)).mean().item()
        for name, loss in candidates().items():
            timings = []
            torch.cuda.reset_peak_memory_stats()
            memory = torch.cuda.memory_allocated()
            for step in range(12):
                torch.cuda.synchronize()
                started = perf_counter()
                value = loss(predictions, relevance, padding)
                gradient, = torch.autograd.grad(value, predictions)
                torch.cuda.synchronize()
                if step >= 2:
                    timings.append(1000 * (perf_counter() - started))
            shifted = loss(predictions.detach().masked_fill(padding, -999), relevance, padding)
            ok = (bool(gradient.isfinite().all()) and not bool(gradient[padding].any())
                  and bool(torch.isclose(value, shifted, atol=1e-6)))
            if name.startswith("neural-"):
                transposed = loss(predictions, relevance, padding, transposed=True)
                transposed_gradient, = torch.autograd.grad(transposed, predictions)
                torch.testing.assert_close(value, transposed, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(gradient, transposed_gradient, atol=1e-6, rtol=1e-5)
            results[name].append(dict(width=width, lengths=sampled["length"].to_list(), milliseconds=median(timings),
                                      extra_cuda_mib=(torch.cuda.max_memory_allocated()-memory)/2**20,
                                      approx_ndcg=float(1-value.detach()), exact_ndcg=exact, valid=ok))
            note(f"{name} width={width}, loss forward/backward={median(timings):.2f} ms, valid={ok}")
    accepted = [name for name, rows in results.items()
                if all(row["valid"] and row["milliseconds"] <= 50 and row["extra_cuda_mib"] <= 2048 for row in rows)]
    neural = [name for name in accepted if name.startswith("neural-") and name != "neural-ndcg-t1.0-s10"]
    choice = min(neural, key=lambda name: np.mean([abs(r["approx_ndcg"]-r["exact_ndcg"]) for r in results[name]]),
                 default=None)
    atomic_text(args.folder/"report.json", json.dumps(dict(complete=True, models=[], benchmark=results,
                selected_neural_ndcg=choice, diffsort_accepted="diffsort" in accepted,
                caps=dict(ms=50, cuda_mib=2048), baseline="neural-ndcg-t1.0-s10"), indent=2))
