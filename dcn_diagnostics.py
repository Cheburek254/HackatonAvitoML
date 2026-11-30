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


def score_frame(args):
    frame, control = context(args)
    frame = frame.with_columns(pl.col("control").alias("score_0"),
        (.85*zscore("control") + .15*pl.col("baseline_dcn")).alias("score_15"),
        (.80*zscore("control") + .20*pl.col("baseline_dcn")).alias("score_20"))
    if not np.array_equal(frame["score_15"].to_numpy(), control["score"].to_numpy()):
        raise ValueError("The fixed 15% DCN blend differs from the saved control")
    return frame


def validation_users(args):
    return (pl.scan_parquet(str(args.data/"val/impressions/part-*.parquet")).select("feed_id", "user_id", "timestamp")
            .sort("feed_id").collect())


def run(args):
    torch.set_num_threads(4)
    frame = score_frame(args)
    users = validation_users(args)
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


def position_contributions(slates, column):
    """Use the full IDCG denominator for all three bands so they sum to full NDCG."""
    ranked = slates.pack(column).masked_fill(~slates.valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    width = ranked.shape[1]
    discount = 1/torch.log2(torch.arange(width, dtype=torch.float64)+2)
    ideal = torch.cat([discount.new_zeros(1), discount.cumsum(0)])[slates.positives]
    gains = slates.targets.gather(1, ranked)*discount/ideal.clamp_min(1e-12)[:, None]
    parts = torch.stack([gains[:, :3].sum(1), gains[:, 3:10].sum(1), gains[:, 10:].sum(1)], dim=1)
    # Match the scorer's NDCG of 1 for feeds with no positives. They always have zero delta.
    parts[ideal == 0, 0] = 1
    return parts.numpy()


def render_length_rule(args, results):
    lines = ["# Вес DCN‑V2 по длине ленты", "",
             "В рабочем бленде вес DCN равен 15%. В новом варианте он равен 20% для лент со 101–150 кандидатами "
             "включительно и 15% для остальных.",
             "Диапазон выбран после просмотра срезов тех же отрезков val. Для независимой проверки нужен другой период.", "",
             "## Полная NDCG и NDCG@10", "",
             "| Отрезок | Лент с 20% | Полная NDCG 15% | Полная NDCG по правилу | Δ | Парный 95% интервал | Δ NDCG@10 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for fold, row in results.items():
        base, gate = row["metrics"]["15% DCN"], row["metrics"]["DCN по длине"]
        interval = row["comparisons"]["rule-15"]["paired"]
        low, high = interval["ci95"]
        lines.append(f"| {fold} | {row['eligible_feeds']} / {row['feeds']} | {base['ndcg']:.8f} | {gate['ndcg']:.8f} | "
                     f"{interval['delta']:+.8f} | [{low:+.8f}, {high:+.8f}] | {gate['ndcg_at_10']-base['ndcg_at_10']:+.8f} |")
    lines.extend(["", "## Вклад позиций в изменение полной NDCG", "",
                  "Для каждой полосы используется полный IDCG ленты. Сумма трёх полос равна изменению полной NDCG.", "",
                  "| Отрезок | Сравнение | Позиции 1–3 | Позиции 4–10 | Позиции 11+ | Всего |",
                  "|---|---|---:|---:|---:|---:|"])
    for fold, row in results.items():
        for key, label in (("15-0", "15% против 0%"), ("rule-15", "Правило против 15%")):
            comparison = row["comparisons"][key]
            bands = " | ".join(f"{value:+.8f}" for value in comparison["delta_by_positions"].values())
            lines.append(f"| {fold} | {label} | {bands} | {comparison['paired']['delta']:+.8f} |")
    lines.extend(["", "## Воспроизведение", "",
                  "Из корня репозитория с локальными прогнозами V4, robust, двух частей XL и DCN‑V2", "", "```powershell",
                  f".\\.venv\\Scripts\\python.exe planned_experiments.py dcn-length-rule "
                  f"--data C:/study/AvitoData/competition --output runs/avito-real/{args.output.name}", "```", "",
                  "## Полный отчёт", "", "```json",
                  (args.folder/"report.json").read_text(encoding="utf-8").rstrip(), "```", ""])
    atomic_text(args.folder/"REPRODUCE.md", "\n".join(lines))


def length_rule(args):
    torch.set_num_threads(4)
    eligible = pl.len().over("feed_id").is_between(101, 150)
    frame = score_frame(args).with_columns(eligible.alias("eligible"),
        pl.when(eligible).then(pl.col("score_20")).otherwise(pl.col("score_15")).alias("score_rule"))
    users = validation_users(args)
    names = {"0% DCN": "score_0", "15% DCN": "score_15", "DCN по длине": "score_rule"}
    results = {}
    for fold_name, mask in FOLDS:
        fold = frame.filter(mask)
        slates = Slates(fold.select(*KEYS, "target", *names.values()), "cpu")
        fold_users = users.filter(mask)
        feed_ids = slates.frame["feed_id"].unique(maintain_order=True).to_numpy()
        if not np.array_equal(feed_ids, fold_users["feed_id"].to_numpy()):
            raise ValueError("Ranked feeds and user bootstrap groups differ")
        quality = {name: ndcg(fold.select(*KEYS, "target", pl.col(column).alias("score"))) for name, column in names.items()}
        positions = {column: position_contributions(slates, column) for column in names.values()}
        for name, column in names.items():
            if abs(positions[column].sum(axis=1).mean() - quality[name]["ndcg"]) > 1e-10:
                raise ValueError("Position contributions did not reproduce full NDCG")
        comparisons = {}
        for key, before, after in (("15-0", "score_0", "score_15"), ("rule-15", "score_15", "score_rule")):
            changes = positions[after]-positions[before]
            delta = changes.sum(axis=1)
            bands = dict(zip(("1–3", "4–10", "11+"), changes.mean(axis=0).tolist(), strict=True))
            comparisons[key] = dict(delta_by_positions=bands, paired=paired_interval(delta, fold_users["user_id"].to_numpy()),
                                    feeds_improved=int((delta > 1e-12).sum()), feeds_worsened=int((delta < -1e-12).sum()))
        switched = fold.filter(pl.col("eligible"))["feed_id"].n_unique()
        results[fold_name] = dict(feeds=len(feed_ids), eligible_feeds=switched, metrics=quality, comparisons=comparisons)
        note(f"{fold_name}: {switched:,}/{len(feed_ids):,} feeds use 20% DCN")
    rows = [metrics(frame.with_columns(pl.col(column).alias("score")), name) for name, column in names.items()]
    report(args, rows, rule=dict(min_candidates=101, max_candidates=150, in_range_dcn_weight=.20, default_dcn_weight=.15),
           split_timestamps=[EARLY_SPLIT, LATE_SPLIT], exploratory_on_reused_validation=True, by_fold=results)
    render_length_rule(args, results)
