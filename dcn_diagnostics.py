"""Measure which validation feeds benefit from the fixed DCN-V2 scores."""

import numpy as np
import polars as pl
import torch

from ensemble import Slates
from evaluation import KEYS, ndcg, zscore
from local_hypotheses import CONFIRM, EARLY, metrics, report
from pair_blend import paired_interval
from planned_experiments import context
from training_queue import atomic_text, note
from v4_followup import EARLY_SPLIT, LATE_SPLIT


WEIGHTS = (0, 15, 20)
COMPARISONS = ((0, 15), (0, 20), (15, 20))
FOLDS = (("Ранняя №1", EARLY), ("Ранняя №2", CONFIRM), ("Поздняя", pl.col("timestamp") >= LATE_SPLIT))


def top_set(slates, values):
    ranked = values.masked_fill(~slates.valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :10]
    return torch.zeros_like(slates.valid).scatter(1, ranked, slates.valid.gather(1, ranked))


def summarize(fold, users):
    columns = {weight: f"score_{weight}" for weight in WEIGHTS}
    slates = Slates(fold.select(*KEYS, "target", "baseline_dcn", *columns.values()), "cpu")
    feed_ids = slates.frame["feed_id"].unique(maintain_order=True).to_numpy()
    if not np.array_equal(users["feed_id"].to_numpy(), feed_ids):
        raise ValueError("Validation users and ranking groups differ")
    scores = {weight: slates.pack(column) for weight, column in columns.items()}
    quality = {weight: slates.per_feed_ndcg(score).numpy().astype(np.float64) for weight, score in scores.items()}
    top = {weight: top_set(slates, score) for weight, score in scores.items()}
    positives = {weight: (members & (slates.targets > 0)).numpy() for weight, members in top.items()}
    top_dcn = top_set(slates, slates.pack("baseline_dcn"))
    length = slates.valid.sum(dim=1).numpy()
    disagreement = (top[0] & ~top_dcn).sum(dim=1).numpy() / np.minimum(length, 10)
    user_ids = users["user_id"].to_numpy()

    def row(label, mask):
        size = int(mask.sum())
        comparisons = {}
        for before, after in COMPARISONS:
            diff = (quality[after]-quality[before])[mask]
            entering = (positives[after] & ~positives[before]).sum(axis=1)[mask]
            leaving = (positives[before] & ~positives[after]).sum(axis=1)[mask]
            comparisons[f"{after}-{before}"] = dict(**paired_interval(diff, user_ids[mask]),
                contribution_to_fold=float(diff.sum()/len(feed_ids)), enter_top10=int(entering.sum()),
                leave_top10=int(leaving.sum()))
        return dict(group=label, feeds=size, ndcg={str(w): float(values[mask].mean()) for w, values in quality.items()},
                    comparisons=comparisons)

    groups = {
        "По длине ленты": (("1–50", length <= 50), ("51–100", (length > 50) & (length <= 100)),
                          ("101–150", (length > 100) & (length <= 150)), ("151+", length > 150)),
        "По расхождению топ‑10": (("До 30%", disagreement <= .3),
                                ("Свыше 30% до 60%", (disagreement > .3) & (disagreement <= .6)),
                                ("Свыше 60%", disagreement > .6)),
    }
    summary = row("Все ленты", np.ones(len(feed_ids), dtype=bool))
    for weight, column in columns.items():
        exact = ndcg(fold.select(*KEYS, "target", pl.col(column).alias("score")))["ndcg"]
        if abs(summary["ndcg"][str(weight)] - exact) > 5e-8:
            raise ValueError("Feed-level NDCG differs from the reference scorer")
        summary["ndcg"][str(weight)] = exact
    slices = {axis: [row(label, mask) for label, mask in bins if mask.any()] for axis, bins in groups.items()}
    return dict(overall=summary, slices=slices)


def render(args, results):
    lines = ["# Вклад DCN‑V2 в ранжирование", "",
             "Меняется только вес исходного DCN‑V2. В остальных компонентах используются сохранённые скоры рабочего бленда.",
             "Степень расхождения — доля кандидатов из топ‑10 бленда без DCN, которых нет в топ‑10 отдельного DCN. "
             "При длине ленты меньше 10 используется фактическое число кандидатов.",
             "При равных скорах кандидат с меткой 0 идёт первым, а внутри равных меток используется порядок по item_id.",
             "Парные интервалы получены бутстрэпом по пользователям. Срезы служат для разведочного анализа.", "",
             "## Воспроизведение", "",
             "Из корня репозитория с локальными прогнозами V4, robust, двух частей XL и DCN‑V2", "",
             "```powershell",
             f".\\.venv\\Scripts\\python.exe planned_experiments.py dcn-slate-diagnostics "
             f"--data C:/study/AvitoData/competition --output runs/avito-real/{args.output.name}",
             "```", ""]
    for fold, result in results.items():
        lines.extend((f"## {fold}", "",
                      "| Группа | Лент | Полная NDCG 0% | 15% | 20% | Δ 15−0 | Δ 20−15 | Топ‑10 вошли / вышли 15−0 | 20−15 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"))
        groups = [result["overall"]]
        groups.extend({**row, "group": f"{axis} · {row['group']}"} for axis, rows in result["slices"].items() for row in rows)
        for row in groups:
            dcn = row["comparisons"]["15-0"]
            extra = row["comparisons"]["20-15"]
            ndcgs = " | ".join(f"{row['ndcg'][str(w)]:.8f}" for w in WEIGHTS)
            lines.append(f"| {row['group']} | {row['feeds']} | {ndcgs} | {dcn['delta']:+.8f} | {extra['delta']:+.8f} | "
                         f"{dcn['enter_top10']} / {dcn['leave_top10']} | {extra['enter_top10']} / {extra['leave_top10']} |")
        lines.append("")
    lines.extend(["## Подробные результаты", "", "Локальный report.json содержит все интервалы, абсолютные метрики и вклад "
                  "каждого сегмента в NDCG отрезка.", "", "```json",
                  (args.folder/"report.json").read_text(encoding="utf-8").rstrip(), "```", ""])
    atomic_text(args.folder/"REPRODUCE.md", "\n".join(lines))


def run(args):
    torch.set_num_threads(4)
    frame, control = context(args)
    frame = frame.with_columns(pl.col("control").alias("score_0"),
        (.85*zscore("control") + .15*pl.col("baseline_dcn")).alias("score_15"),
        (.80*zscore("control") + .20*pl.col("baseline_dcn")).alias("score_20"))
    if not np.array_equal(frame["score_15"].to_numpy(), control["score"].to_numpy()):
        raise ValueError("The fixed 15% DCN blend differs from the saved control")
    users = (pl.scan_parquet(str(args.data/"val/impressions/part-*.parquet")).select("feed_id", "user_id", "timestamp")
             .sort("feed_id").collect())
    results = {}
    for (name, mask), expected in zip(FOLDS, (3636, 3654, 7133), strict=True):
        fold_users = users.filter(mask)
        if len(fold_users) != expected:
            raise ValueError(f"{name} has a different number of validation feeds")
        results[name] = summarize(frame.filter(mask), fold_users)
        note(f"{name}: {expected:,} feeds")
    rows = [metrics(frame.with_columns(pl.col(f"score_{w}").alias("score")), f"dcn-{w}pct") for w in WEIGHTS]
    report(args, rows, split_timestamps=[EARLY_SPLIT, LATE_SPLIT], by_fold=results)
    render(args, results)
