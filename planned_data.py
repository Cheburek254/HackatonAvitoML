"""Temporal teacher targets and a matched item-neighbour graph control."""

from functools import partial
import json
from time import perf_counter

import numpy as np
import polars as pl
import torch

from evaluation import KEYS, attach_scores
from training_queue import atomic_text, note
from v4_followup import SEED, SIZE, historic_stats, scan_train, write_scores


def selected_rows(files, columns, manifest):
    rows = (scan_train(files, list(dict.fromkeys([*columns, "feed_id", "timestamp"])))
            .filter(pl.col("timestamp").is_between(manifest["timestamp"].min(), manifest["timestamp"].max()))
            .join(manifest.lazy().select("feed_id"), on="feed_id", how="semi").collect())
    if rows.height != SIZE or rows["feed_id"].n_unique() != SIZE:
        raise ValueError("Training sample must contain exactly 200,000 unique feeds")
    return rows


def teacher(args):
    from catboost import CatBoostRanker
    import ranker

    if not ranker.__file__.startswith(str(args.v4_code)):
        raise ValueError("Expected the pinned V4 feature implementation for the teacher")
    started = perf_counter()
    train_dir = args.data/"train"
    files = sorted((train_dir/"impressions").glob("part-*.parquet"))
    earlier = pl.read_parquet(args.prior/"period/train-feeds.parquet")
    later = pl.read_parquet(args.previous/"train-feeds.parquet")
    cutoff = earlier["timestamp"].min()
    if earlier["timestamp"].max() >= later["timestamp"].min() or earlier.join(later, on="feed_id", how="semi").height:
        raise ValueError("Teacher training feeds must be strictly earlier than the student feeds")
    features = ranker.VARIANTS["din-events-v3-qsm"]
    model_path = args.folder/"teacher.cbm"
    columns = ["user_embedding", *ranker.CANDIDATE_COLUMNS, *ranker.HISTORY_COLUMNS,
               "history__event_type", "history__event_source", "pos"]
    union = pl.concat([earlier, later])
    ids = (scan_train(files, ["feed_id", "timestamp", "item_id"])
           .filter(pl.col("timestamp").is_between(cutoff, later["timestamp"].max()))
           .join(union.lazy().select("feed_id"), on="feed_id", how="semi").select("item_id").collect())
    stats, feeds = historic_stats(files, ids, cutoff)
    item_id, shows, clicks, positions, _, prior = stats
    stats = (item_id, shows, clicks, positions, prior)
    del ids
    expand = partial(ranker.expand_batch, embeddings=ranker.open_embeddings(train_dir), features=features,
                     reference=None, global_stats=stats, is_train=False)

    if model_path.is_file():
        model = CatBoostRanker().load_model(str(model_path))
    else:
        train = selected_rows(files, [*columns, "target"], earlier)
        blocks = []
        for batch in train.iter_slices(1024):
            blocks.append(expand(batch, labeled=True).select("feed_id", "target", *features))
            if len(blocks) % 25 == 0:
                note(f"Teacher features {min(len(blocks)*1024, SIZE):,}/{SIZE:,} feeds")
        candidates = pl.concat(blocks)
        del blocks, train
        pool = ranker.make_pool(candidates, features, 8, labeled=True)
        del candidates
        model = CatBoostRanker(loss_function="QuerySoftMax", iterations=800, depth=7, learning_rate=.1,
                               random_seed=SEED, task_type="GPU", devices="0", allow_writing_files=False)
        model.fit(pool, verbose=25)
        del pool
        temporary = model_path.with_suffix(".tmp")
        model.save_model(str(temporary))
        temporary.replace(model_path)
    student = selected_rows(files, columns, later)
    predictions = []
    for batch in student.iter_slices(1024):
        predictions.append(ranker.score_batch(model, expand(batch, labeled=False), 8, device="gpu"))
        if len(predictions) % 25 == 0:
            note(f"Teacher scores {min(len(predictions)*1024, SIZE):,}/{SIZE:,} student feeds")
    scored = pl.concat(predictions)
    attach_scores(student.select(*KEYS).explode("item_id"), scored)
    write_scores(scored, args.folder/"teacher_predictions.parquet")
    meta = dict(teacher_feeds=SIZE, student_feeds=SIZE, teacher_timestamps=[cutoff, earlier["timestamp"].max()],
                student_timestamps=[later["timestamp"].min(), later["timestamp"].max()], past_stats_feeds=feeds,
                trees=model.tree_count_, teacher_stats_cutoff=cutoff, seconds=perf_counter()-started)
    atomic_text(args.folder/"teacher.json", json.dumps(meta, indent=2))


class TeacherDataset:
    def __init__(self, source, scores):
        verified = attach_scores(source.feeds.rows.select(*KEYS).explode("item_id"), pl.read_parquet(scores)).sort(KEYS)
        ids = verified["feed_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        ends = np.r_[starts[1:], len(ids)]
        self.bounds = dict(zip(ids[starts], zip(starts, ends, strict=True), strict=True))
        self.items = verified["item_id"].to_numpy()
        self.values = verified["score"].to_numpy()
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        sample = self.source[index]
        feed, items, *_, target = sample
        first, stop = self.bounds[feed]
        positions = np.searchsorted(self.items[first:stop], items) + first
        return (*sample[:-1], torch.stack((target, torch.from_numpy(self.values[positions])), dim=-1))


class ItemGraph:
    """Bipartite cosine similarity using the same item/user history edges as EDG4Rec."""

    def __init__(self, train, validation):
        from scipy.sparse import csr_matrix

        self.csr = csr_matrix
        edges = (train.select("row", "user_id", pl.col("history__item_id").list.head(32).alias("item_id"))
                 .explode("item_id").filter((pl.col("item_id") > 0) & (pl.col("user_id") > 0))
                 .group_by("item_id", "user_id").agg(pl.col("row").min()).sort("row"))
        self.items = np.unique(np.concatenate([frame["item_id"].explode().to_numpy() for frame in (train, validation, edges)]))
        self.user_count = edges["user_id"].n_unique()
        self.edge_users = np.unique(edges["user_id"].to_numpy(), return_inverse=True)[1]
        self.edge_items = np.searchsorted(self.items, edges["item_id"].to_numpy())
        self.edge_rows = edges["row"].to_numpy()

    def snapshot(self, row):
        stop = np.searchsorted(self.edge_rows, row)
        self.graph = self.csr((np.ones(stop, dtype=np.float32), (self.edge_items[:stop], self.edge_users[:stop])),
                              shape=(len(self.items), self.user_count))
        self.degree = self.graph.getnnz(axis=1)
        self.graph.data *= np.repeat(1/np.sqrt(self.degree.clip(min=1)).astype(np.float32), self.degree)

    def score(self, batch):
        view = batch.select(pl.col("history__item_id").list.head(32).alias("history"))
        lengths = view["history"].list.len().fill_null(0).to_numpy()
        histories = view.filter(pl.col("history").list.len() > 0)["history"].explode().fill_null(0).to_numpy()
        owners = np.repeat(np.arange(len(batch)), lengths)
        indices = np.searchsorted(self.items, histories).clip(max=len(self.items)-1)
        known = (histories > 0) & (self.items[indices] == histories) & (self.degree[indices] > 0)
        age = np.arange(len(histories)) - np.repeat(np.cumsum(lengths)-lengths, lengths)
        weights = np.exp2(-age.astype(np.float32)/8)
        queries = self.csr((weights[known], (owners[known], indices[known])), shape=(len(batch), len(self.items)))
        user_profiles = queries @ self.graph
        items = np.searchsorted(self.items, batch["item_id"].explode().to_numpy())
        owners = np.repeat(np.arange(len(batch)), batch["item_id"].list.len().to_numpy())
        self_match = np.asarray(queries[owners, items]).ravel()
        score = np.asarray(user_profiles[owners].multiply(self.graph[items]).sum(axis=1)).ravel() - self_match
        score = np.maximum(score, 0)
        mass = np.asarray(queries.sum(axis=1)).ravel()[owners] - self_match
        normalized = score/np.maximum(mass, 1e-6)
        return np.column_stack((score, normalized, np.log1p(self.degree[items]), self_match)).astype(np.float32)


def item_knn(args):
    from catboost import CatBoostRanker, Pool
    from ranker import feed_batches

    columns = (*KEYS, "timestamp", "target", "user_id", "history__item_id")
    train = (pl.concat(list(feed_batches(args.data/"train", columns, SIZE)))
             .sort(["timestamp", "feed_id"]).with_row_index("row").with_columns((pl.col("timestamp")//86400).alias("day")))
    val = pl.concat(list(feed_batches(args.data/"val", columns)))
    if train.height != SIZE or train["timestamp"].max() >= val["timestamp"].min():
        raise ValueError("Graph control must match EDG4Rec and end before validation")
    graph = ItemGraph(train, val)
    features = []
    for day in train.partition_by("day", maintain_order=True):
        graph.snapshot(day["row"][0])
        features.extend(graph.score(batch) for batch in day.iter_slices(64))
        note(f"KNN graph features {day['row'][-1]+1:,}/{SIZE:,} feeds")
    graph.snapshot(SIZE)
    validation = np.concatenate([graph.score(batch) for batch in val.iter_slices(64)])
    del graph
    pool = Pool(np.concatenate(features), label=train["target"].explode().to_numpy(),
                group_id=np.repeat(train["feed_id"].to_numpy(), train["item_id"].list.len().to_numpy()))
    del features
    ranker = CatBoostRanker(task_type="GPU", devices="0", loss_function="QuerySoftMax", iterations=200,
                            depth=4, learning_rate=.1, random_seed=SEED, verbose=20, allow_writing_files=False)
    ranker.fit(pool)
    ranker.save_model(str(args.folder/"model.cbm"))
    scores = val.select(*KEYS).explode("item_id").with_columns(
        pl.Series("score", ranker.predict(validation).astype(np.float32)), pl.Series("supported", validation[:, 2] > 0))
    write_scores(scores, args.folder/"val_predictions.parquet")
    return scores
