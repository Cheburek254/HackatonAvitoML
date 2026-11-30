"""Compare graph features, reference history sizes and QSM on temporal folds."""

import json
from functools import partial
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from evaluation import KEYS, attach_scores, ndcg, zscore
from local_hypotheses import CONFIRM, EARLY, blend, metrics, report, xl_pair_signals
from planned_experiments import context, paired_delta, trials_for
from training_queue import atomic_text, note
from v4_followup import LATE_SPLIT, SEED, SIZE, historic_stats, scan_train, scores_into, write_scores
from v4_extensions import TemporalProfiles, tensor_vectors


GRAPH_COLUMNS = ("graph_user_cosine", "graph_history_cosine", "graph_log_neighbors", "graph_coherence")
GRAPH_SOURCES = 1_000_000
RESERVE = 30_000
WEIGHTS = (0., .025, .05, .1)
LATE = pl.col("timestamp") >= LATE_SPLIT


def graph_signal(control, scores):
    data = attach_scores(control.rename({"score": "baseline"}), scores)
    data = data.join(scores.select(*KEYS, "supported"), on=KEYS, validate="1:1")
    data = data.with_columns(pl.when("supported").then(pl.col("score")).alias("signal"))
    return data.with_columns(zscore("signal").fill_null(0).alias("signal"))


def graph_mix(data, weight, shrink=False):
    signal = pl.col("signal")
    if shrink:
        signal *= pl.when(pl.col("neighbors") == 1).then(.5).otherwise(1.)
    return data.with_columns(((1-weight)*pl.col("baseline") + weight*signal).alias("score"))


def top_members(data, column):
    return (data.sort(["feed_id", column, "target", "item_id"], descending=[False, True, False, False])
            .with_columns(pl.int_range(pl.len()).over("feed_id").alias("rank"))
            .filter((pl.col("rank") < 10) & (pl.col("target") > 0)).select(KEYS))


def diagnostics(args):
    _, control = context(args)
    path = args.runs/"v4-extensions-200k/edg4rec/val_predictions.parquet"
    data = graph_signal(control, pl.read_parquet(path)).with_columns(pl.col("supported").sum().over("feed_id").alias("known"))
    comparison = graph_mix(data, .1)
    slices = {}
    for split, mask in (("early-1", EARLY), ("early-2", CONFIRM), ("late", LATE)):
        fold = comparison.filter(mask)
        total = fold["feed_id"].n_unique()
        slices[split] = []
        for label, group in (("0–1", pl.col("known") <= 1), ("2–4", pl.col("known").is_between(2, 4)),
                             ("5+", pl.col("known") >= 5)):
            part = fold.filter(group)
            count = part["feed_id"].n_unique()
            if not count:
                continue
            base = ndcg(part.drop("score").rename({"baseline": "score"}))
            new = ndcg(part)
            before, after = top_members(part, "baseline"), top_members(part, "score")
            delta = new["ndcg"] - base["ndcg"]
            slices[split].append(dict(supported_candidates=label, feeds=count, base_ndcg=base["ndcg"],
                graph_ndcg=new["ndcg"], delta=delta, contribution=delta*count/total,
                positives_entering_top10=after.join(before, on=KEYS, how="anti").height,
                positives_leaving_top10=before.join(after, on=KEYS, how="anti").height))
    report(args, [metrics(control, "fixed-control"), metrics(comparison, "edg4rec-fixed-10pct")],
           weight=.1, by_split_and_coverage=slices, holdout_paired_bootstrap=paired_delta(args, control, comparison))


def qsm_blends(args, sources):
    from dcn_attention import score_mix

    raw = xl_pair_signals(args)
    raw = scores_into(raw, args.runs/"dcn-v2-vs-mlp-200k/dcn-v2-val.parquet", "baseline_dcn")
    control = score_mix(blend(raw, pl.col("gru_with_xl")).rename({"score": "control"}), 0.)
    baseline = metrics(control, "fixed-control")
    if abs(baseline["holdout"]["ndcg"] - .377325410772094) > 1e-8:
        raise ValueError("QSM experiment failed to reproduce the established control")
    results, splits, paired = [baseline], {}, {}
    for name, path in sources.items():
        data = scores_into(raw, path, "qsm_candidate")
        mixed = (.5*pl.col("qsm") + .5*pl.col("qsm_candidate")).alias("mixed_qsm")
        data = data.with_columns(mixed)
        final = blend(data, pl.col("gru_with_xl"), qsm=zscore("mixed_qsm")).rename({"score": "control"})
        comparison = score_mix(final, 0.)
        results.append(metrics(comparison, name))
        splits[name] = [ndcg(comparison.filter(mask))["ndcg"] for mask in (EARLY, CONFIRM)]
        paired[name] = paired_delta(args, control, comparison)
    splits["fixed-control"] = [ndcg(control.filter(mask))["ndcg"] for mask in (EARLY, CONFIRM)]
    return results, dict(component_replacement=.5, early_splits=splits, holdout_paired_bootstrap=paired)


def full_qsm(args):
    qsm = args.team_output/"merged/din-events-v3-qsm/val_predictions.parquet"
    rows, settings = qsm_blends(args, {"half-full-qsm": qsm})
    train_feeds = json.loads((qsm.parent.parent/"report.json").read_text(encoding="utf-8"))["train_feeds"]
    report(args, rows, train_feeds=train_feeds, **settings)


def temporal_selection(args):
    files = sorted((args.data/"train/impressions").glob("part-*.parquet"))
    keys = scan_train(files, ["feed_id", "timestamp"]).collect().sort(["timestamp", "feed_id"])
    if keys["feed_id"].n_unique() != keys.height:
        raise ValueError("Expected unique train feed IDs")
    reserve = keys.tail(RESERVE)
    fitting = keys.filter(pl.col("timestamp") < reserve["timestamp"].min()).tail(SIZE)
    cutoff = int(fitting["timestamp"].min()) // 86400 * 86400
    history = keys.filter(pl.col("timestamp") < cutoff).tail(GRAPH_SOURCES)
    if fitting.height != SIZE or reserve.height != RESERVE or history.height != GRAPH_SOURCES:
        raise ValueError("Insufficient feeds for the chronological graph experiment")
    note(f"Temporal graph selection: fit {fitting['timestamp'].min()}–{fitting['timestamp'].max()}, "
         f"reserve {reserve['timestamp'].min()}–{reserve['timestamp'].max()}, snapshot before {cutoff}")
    return files, fitting, reserve, history, cutoff


def matching_batches(files, columns, manifest):
    ids = manifest.lazy().select("feed_id")
    timestamps = pl.col("timestamp").is_between(manifest["timestamp"].min(), manifest["timestamp"].max())
    for start in range(0, len(files), 16):
        rows = (scan_train(files[start:start+16], columns).filter(timestamps)
                .join(ids, on="feed_id", how="semi").collect())
        if rows.height:
            yield rows


def snapshot(files, history, known, path):
    if path.is_file():
        return load_snapshot(path)
    parts = []
    cols = ("feed_id", "timestamp", "user_id", "user_embedding", "history__item_id")
    embeddings = []
    total = 0
    for rows in matching_batches(files, cols, history):
        total += rows.height
        edges = (rows.select("feed_id", "timestamp", "user_id", pl.col("history__item_id").list.head(32).alias("item_id"))
                 .explode("item_id").filter((pl.col("user_id") > 0) & (pl.col("item_id") > 0))
                 .join(known, on="item_id", how="semi").sort(["timestamp", "feed_id"])
                 .unique(["item_id", "user_id"], keep="first"))
        if not edges.height:
            continue
        users = edges.select("feed_id").unique()
        vectors = rows.select("feed_id", "user_embedding").join(users, on="feed_id", how="semi")
        matrix = tensor_vectors(vectors["user_embedding"].list.to_array(128).to_numpy())
        embeddings.append(vectors.select("feed_id").with_columns(pl.Series("vector", matrix)))
        parts.append(edges)
    if total != history.height or not parts:
        raise ValueError(f"Graph history scan returned {total:,}/{history.height:,} feeds")
    edges = pl.concat(parts).sort(["timestamp", "feed_id"]).unique(["item_id", "user_id"], keep="first")
    del parts
    ids, index = np.unique(edges["item_id"].to_numpy(), return_inverse=True)
    vectors = pl.concat(embeddings).sort("feed_id")
    matrix = vectors["vector"].to_numpy()
    vector_index = np.searchsorted(vectors["feed_id"].to_numpy(), edges["feed_id"].to_numpy())
    counts = np.bincount(index).astype(np.int32)
    sums = np.zeros((len(ids), 32), dtype=np.float32)
    for start in range(0, len(index), 131072):
        block = slice(start, start+131072)
        np.add.at(sums, index[block], matrix[vector_index[block]])
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, items=ids, counts=counts, sums=sums)
    temporary.replace(path)
    note(f"Graph snapshot from {total:,} feeds covers {len(ids):,} distinct items")
    return load_snapshot(path)


def load_snapshot(path):
    profile = TemporalProfiles.__new__(TemporalProfiles)
    with np.load(path, allow_pickle=False) as data:
        profile.items, profile.counts, profile.sums = (data[name] for name in ("items", "counts", "sums"))
    return profile


def graph_keys(rows):
    return rows.select(*KEYS, "timestamp", "target").explode("item_id", "target")


def score_graph(rows, profile, embeddings):
    return np.concatenate([profile.score(batch, embeddings) for batch in rows.iter_slices(512)])


def new_graph_model(gpu, depth, trees):
    from catboost import CatBoostRanker

    return CatBoostRanker(loss_function="QuerySoftMax", iterations=trees, depth=depth, learning_rate=.1,
                         random_seed=SEED, task_type="GPU", devices=gpu, gpu_ram_part=.65,
                         thread_count=8, allow_writing_files=False)


def save_model(model, path):
    temporary = path.with_suffix(".tmp.cbm")
    model.save_model(str(temporary))
    temporary.replace(path)


def graph_history(args):
    from accelerator import select_gpu
    from catboost import CatBoostRanker, Pool
    from ranker import feed_batches, open_embeddings

    note(f"GPU: {select_gpu(args.gpu).name}")
    files, fitting, reserve, history, cutoff = temporal_selection(args)
    columns = (*KEYS, "timestamp", "target", "user_id", "user_embedding",
               "history__item_id", "history__item_id__embedding_idx")
    train = pl.concat(list(matching_batches(files, columns, fitting)))
    extra = pl.concat(list(matching_batches(files, columns, reserve)))
    val = pl.concat(list(feed_batches(args.data/"val", columns)))
    if train.height != SIZE or extra.height != RESERVE or train["timestamp"].max() >= val["timestamp"].min():
        raise ValueError("Temporal graph fitting rows do not match the requested split")
    _, control = context(args)
    reference = [ndcg(control.filter(mask))["ndcg"] for mask in (EARLY, CONFIRM)]
    known = pl.concat([rows.select("item_id").explode("item_id").unique() for rows in (train, val, extra)]).unique()
    train_embeddings = open_embeddings(args.data/"train")
    val_embeddings = open_embeddings(args.data/"val")
    results, details = [metrics(control, "fixed-control")], {}
    for size in (SIZE, GRAPH_SOURCES):
        label = f"graph-{size//1000}k"
        model_path = args.folder/f"{label}.cbm"
        profile = snapshot(files, history.tail(size), known, args.folder/f"{label}.npz")
        if model_path.is_file():
            model = CatBoostRanker().load_model(str(model_path))
        else:
            training = score_graph(train, profile, train_embeddings)
            if not np.any(training[:, 2] > 0):
                raise ValueError("No graph coverage on fitting feeds")
            pool = Pool(training, label=train["target"].explode().to_numpy(),
                        group_id=np.repeat(train["feed_id"].to_numpy(), train["item_id"].list.len().to_numpy()))
            del training
            model = new_graph_model("0", 4, 200)
            model.fit(pool, verbose=20)
            del pool
            save_model(model, model_path)
        keep = {}
        for fold, feeds, embeddings in (("val", val, val_embeddings), ("reserve", extra, train_embeddings)):
            matrix = score_graph(feeds, profile, embeddings)
            scores = graph_keys(feeds).with_columns(
                pl.Series("score", model.predict(matrix).astype(np.float32)),
                pl.Series("supported", matrix[:, 2] > 0),
                pl.Series("neighbors", np.rint(np.expm1(matrix[:, 2])).astype(np.int32)))
            write_scores(scores, args.folder/f"{label}-{fold}.parquet")
            keep[f"{fold}_coverage"] = float(scores["supported"].mean())
            keep[f"{fold}_standalone"] = ndcg(scores)
        scores = pl.read_parquet(args.folder/f"{label}-val.parquet")
        data = graph_signal(control, scores).join(scores.select(*KEYS, "neighbors"), on=KEYS, validate="1:1")
        for shrink in (False, True):
            name = label + ("-shrink-single-neighbor" if shrink else "")
            mix = partial(graph_mix, shrink=shrink)
            trials = trials_for(data, mix, reference, WEIGHTS)
            selected = max(trials, key=lambda row: row["min_gain"])
            challenger = max((row for row in trials if row["weight"]), key=lambda row: row["min_gain"])
            comparison = mix(data, challenger["weight"])
            details[name] = dict(**keep, trials=trials, selected=selected, challenger=challenger,
                                 holdout_paired_bootstrap=paired_delta(args, control, comparison))
            results.append(metrics(comparison, name))
        del profile
    report(args, results, train_feeds=SIZE, iterations=200, history_feeds=[SIZE, GRAPH_SOURCES],
           holdout_reserve_feeds=RESERVE, snapshot_cutoff=cutoff, fit_timestamps=[fitting["timestamp"].min(), fitting["timestamp"].max()],
           reserved_timestamps=[reserve["timestamp"].min(), reserve["timestamp"].max()], variants=details)


def qsm_graph(args):
    from accelerator import select_gpu
    from catboost import CatBoostRanker

    note(f"GPU: {select_gpu(args.gpu).name}")
    sys.path.insert(0, str(args.v4_code))
    import ranker
    if not ranker.__file__.startswith(str(args.v4_code)):
        raise RuntimeError("Expected the V4 ranker from the pinned worktree")

    files, fitting, reserve, _, cutoff = temporal_selection(args)
    cache = args.output/"graph-history-200k/graph-1000k.npz"
    profile = load_snapshot(cache)
    base = ranker.VARIANTS["din-events-v3-qsm"]
    columns = list(dict.fromkeys([*KEYS, "timestamp", "user_id", "target", "pos", "user_embedding",
                *ranker.CANDIDATE_COLUMNS, *ranker.HISTORY_COLUMNS, "history__event_type", "history__event_source"]))
    val = list(ranker.feed_batches(args.data/"val", columns))
    extra = list(matching_batches(files, columns, reserve))
    history_ids = [frame.select("item_id").explode("item_id").unique() for frame in
                   [*val, *extra, *matching_batches(files, ("feed_id", "timestamp", "item_id"), fitting)]]
    ids = pl.concat(history_ids).unique().with_columns(pl.concat_list("item_id").alias("item_id"))
    del history_ids
    stats, stats_feeds = historic_stats(files, ids, cutoff)
    history_stats = (stats[0], stats[1], stats[2], stats[3], stats[-1])
    del stats, ids
    train_embeddings = ranker.open_embeddings(args.data/"train")
    val_embeddings = ranker.open_embeddings(args.data/"val")

    def features(rows, embeddings):
        candidates = ranker.expand_batch(rows, embeddings, True, base, reference=None,
                                         global_stats=history_stats, is_train=False)
        matrix = profile.score(rows, embeddings)
        return candidates.select(*KEYS, "target", *base).with_columns(
            pl.Series("timestamp", np.repeat(rows["timestamp"].to_numpy(), rows["item_id"].list.len().to_numpy())),
            *[pl.Series(name, matrix[:, i]) for i, name in enumerate(GRAPH_COLUMNS)])

    timings, standalone, independent, sources = {}, [], {}, {}
    shards = args.folder/"feature-cache"
    shards.mkdir(exist_ok=True)
    for mode, columns_for_model in (("qsm-control", base), ("qsm-graph", [*base, *GRAPH_COLUMNS])):
        started = perf_counter()
        model_path = args.folder/f"{mode}.cbm"
        if model_path.is_file():
            model = CatBoostRanker().load_model(str(model_path))
        else:
            cached = []
            if not (shards/"complete.json").is_file():
                count = 0
                for index, rows in enumerate(matching_batches(files, columns, fitting)):
                    path = shards/f"batch-{index:03d}.parquet"
                    if not path.is_file():
                        block = pl.concat([features(batch, train_embeddings) for batch in rows.iter_slices(512)])
                        write_scores(block, path)
                    count += rows.height
                    cached.append(path.name)
                    note(f"QSM features {count:,}/{SIZE:,} feeds")
                if count != SIZE:
                    raise ValueError("QSM feature preparation did not receive all fitting feeds")
                atomic_text(shards/"complete.json", json.dumps(cached))
            paths = [shards/name for name in json.loads((shards/"complete.json").read_text(encoding="utf-8"))]
            candidates = pl.read_parquet(paths, columns=["feed_id", "target", *columns_for_model], rechunk=False)
            pool = ranker.make_pool(candidates, columns_for_model, 8, labeled=True)
            del candidates
            model = new_graph_model("0", 7, 800)
            model.fit(pool, verbose=25)
            del pool
            save_model(model, model_path)
        for fold, rows, embeddings in (("val", val, val_embeddings), ("reserve", extra, train_embeddings)):
            blocks = []
            for part in rows:
                for batch in part.iter_slices(512):
                    scored = features(batch, embeddings)
                    scores = ranker.score_batch(model, scored, 8, "gpu")
                    blocks.append(scored.select(*KEYS, "timestamp", "target", "history_length")
                                  .with_columns(scores["score"]))
            scored = pl.concat(blocks)
            if fold == "val":
                path = args.folder/f"{mode}-val.parquet"
                write_scores(scored.select(*KEYS, "score"), path)
                standalone.append(metrics(scored, f"{mode}-standalone"))
                sources[f"half-{mode}"] = path
            else:
                independent[mode] = {"feeds": scored["feed_id"].n_unique(), **ndcg(scored)}
        timings[mode] = round(perf_counter()-started, 2)
    rows, settings = qsm_blends(args, sources)
    report(args, rows+standalone, train_feeds=SIZE, iterations=800, graph_columns=GRAPH_COLUMNS,
           earlier_stats_feeds=stats_feeds, snapshot_cutoff=cutoff, holdout_reserve=independent,
           reserved_timestamps=[reserve["timestamp"].min(), reserve["timestamp"].max()], seconds_by_model=timings,
           **settings)


def run(args):
    tasks = {"graph-slate-diagnostics": diagnostics, "full-qsm-blend": full_qsm,
             "graph-history-200k": graph_history, "qsm-graph-200k": qsm_graph}
    tasks[args.stage](args)
