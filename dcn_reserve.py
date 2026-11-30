"""Verify the frozen DCN feed-length rule on a later train block."""

from hashlib import file_digest
import json
from types import SimpleNamespace

import numpy as np
import polars as pl

from evaluation import KEYS, attach_scores, ndcg, zscore
from graph_followups import RESERVE, reserve_qsm, temporal_selection
from local_hypotheses import blend, report
from training_queue import note
from v4_followup import SIZE, init_neural, materialize_adaptation, scores_into, write_scores


MIN_CANDIDATES = 101
MAX_CANDIDATES = 150


def reserve_dcn(args, neural, torch, files, reserve):
    from dcn_compare import BATCH_SIZE, Ranker

    source = args.runs/"qsm-followups-20261129/dcn-second-period-200k"
    manifest = pl.read_parquet(source/"train-feeds.parquet")
    training = json.loads((source/"report.json").read_text(encoding="utf-8"))
    first, last = manifest["timestamp"].min(), manifest["timestamp"].max()
    if (manifest["feed_id"].n_unique() != SIZE or last >= reserve["timestamp"].min()
            or manifest.join(reserve, on="feed_id", how="semi").height
            or [first, last] != training["train_timestamps"]):
        raise ValueError("The saved DCN manifest overlaps the reserve or differs from its report")
    checkpoint = torch.load(source/"model.pt", map_location="cpu", weights_only=True)
    if (checkpoint["name"], checkpoint["epoch"]) != ("dcn-v2", training["challenger"]["epoch"]):
        raise ValueError("DCN checkpoint differs from the preselected saved model")
    cache = args.folder/"dcn-reserve.parquet"
    if cache.is_file():
        return pl.read_parquet(cache), [first, last], checkpoint["epoch"]

    dataset, history_feeds = materialize_adaptation(args, neural, files, reserve, history_cutoff=first)
    if history_feeds != training["past_stats_feeds"]:
        raise ValueError("Temporal statistics differ from the history used in DCN training")
    model = Ranker("dcn-v2")
    model.load_state_dict(checkpoint["state_dict"])
    model.cuda()
    note(f"Predicting the frozen DCN on {len(dataset):,} reserve feeds")
    predictions = neural.scores(model, neural.loader(dataset, BATCH_SIZE, prefetch=True), "cuda")
    write_scores(predictions, cache)
    note(f"Saved DCN predictions for {predictions.height:,} candidates")
    return predictions, [first, last], checkpoint["epoch"]


def submission(args):
    source = args.runs/"submission-377325"
    control_file = source/"submission.parquet"
    template = args.data/"sample_submission.parquet"
    template_schema = pl.read_parquet_schema(template)
    sample = pl.read_parquet(template, columns=KEYS)
    original = pl.read_parquet(control_file)
    info = json.loads((source/"report.json").read_text(encoding="utf-8"))
    with control_file.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("The working submission differs from its archived checksum")
    if not original.select(KEYS).equals(sample) or original.schema != template_schema:
        raise ValueError("The working submission differs from the contest template")

    frame = sample
    for name in ("qsm", "gru4", "lgbm", "rob", "xl2", "xl3"):
        frame = scores_into(frame, args.runs.parents[1]/info["saved_test_scores"][name], name)
    for name in ("gru3", "fifth", "second"):
        frame = scores_into(frame, source/f"{name}-test.parquet", name)
    frame = frame.with_columns(
        (.40*pl.col("qsm") + .30*pl.col("gru4") + .15*pl.col("gru3") + .15*pl.col("lgbm")).alias("base"),
        (.5*(pl.col("fifth") + pl.col("second"))).alias("gru_control"),
        (.5*(pl.col("xl2") + pl.col("xl3"))).alias("xl_pair"),
    ).with_columns((.75*pl.col("gru_control") + .25*zscore("xl_pair")).alias("gru_with_xl"))
    pre_dcn = blend(frame, pl.col("gru_with_xl")).select(*KEYS, zscore("score").alias("pre_dcn"))
    pre_dcn = scores_into(pre_dcn, source/"dcn-test.parquet", "dcn")
    rebuilt = pre_dcn.with_columns((.85*pl.col("pre_dcn") + .15*pl.col("dcn")).alias("score"))
    rebuilt = attach_scores(sample, rebuilt).cast(template_schema).select(*template_schema)
    if not rebuilt.equals(original):
        raise ValueError("Saved test predictions did not exactly reproduce the working submission")
    changed = (pl.len().over("feed_id").is_between(MIN_CANDIDATES, MAX_CANDIDATES))
    result = pre_dcn.with_columns(pl.when(changed).then(.80*pl.col("pre_dcn") + .20*pl.col("dcn"))
                                  .otherwise(.85*pl.col("pre_dcn") + .15*pl.col("dcn")).alias("score"))
    result = attach_scores(sample, result).cast(template_schema).select(*template_schema)
    path = args.folder/"submission.parquet"
    write_scores(result, path)
    if not pl.read_parquet(path).equals(result) or pl.read_parquet_schema(path) != template_schema:
        raise ValueError("The written submission failed the template verification")
    with path.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    note(f"Verified the separate submission on {sample.height:,} candidates")
    return dict(file=path.name, sha256=sha, candidates=sample.height, feeds=sample["feed_id"].n_unique(),
                feeds_with_20pct=sample.filter(changed)["feed_id"].n_unique())


def run(args):
    neural, torch = init_neural(args)
    from dcn_diagnostics import position_contributions
    from ensemble import Slates
    from pair_blend import paired_interval

    # Import the pinned neural implementation first, so QSM uses the same pinned ranker.
    files, fitting, reserve, _, cutoff = temporal_selection(args)
    if fitting["timestamp"].max() >= reserve["timestamp"].min():
        raise ValueError("QSM fitting period overlaps the reserve")
    source = args.runs/"graph-followups-20261130"
    qsm_args = SimpleNamespace(data=args.data, output=source, v4_code=args.v4_code)
    qsm_cache, users_cache = (args.folder/path for path in ("qsm-reserve.parquet", "reserve-users.parquet"))
    if qsm_cache.is_file() and users_cache.is_file():
        qsm, users = pl.read_parquet(qsm_cache), pl.read_parquet(users_cache)
    else:
        qsm, users = reserve_qsm(qsm_args, files, reserve, cutoff)
        write_scores(qsm, qsm_cache)
        write_scores(users, users_cache)
    predicted, training_period, epoch = reserve_dcn(args, neural, torch, files, reserve)
    data = attach_scores(qsm.rename({"score": "qsm"}), predicted).with_columns(zscore("score").alias("dcn")).drop("score")
    baseline = data.with_columns((.85*pl.col("qsm") + .15*pl.col("dcn")).alias("score"))
    eligible = pl.len().over("feed_id").is_between(MIN_CANDIDATES, MAX_CANDIDATES)
    challenger = baseline.with_columns(pl.when(eligible).then(.80*pl.col("qsm") + .20*pl.col("dcn"))
                                       .otherwise(pl.col("score")).alias("score"))
    aligned = attach_scores(baseline.rename({"score": "fixed"}), challenger).rename({"score": "rule"})
    slates = Slates(aligned, "cpu")
    if not np.array_equal(users["feed_id"].to_numpy(), slates.frame["feed_id"].unique(maintain_order=True).to_numpy()):
        raise ValueError("Resampling users do not match the ranking feeds")
    bands = position_contributions(slates, "rule") - position_contributions(slates, "fixed")
    delta = bands.sum(axis=1)
    absolute = {"fixed-15": ndcg(baseline), "length-rule": ndcg(challenger)}
    if abs(delta.mean() - (absolute["length-rule"]["ndcg"] - absolute["fixed-15"]["ndcg"])) > 1e-10:
        raise ValueError("Position contributions did not reproduce the reserve NDCG difference")
    note(f"Reserve full NDCG delta {delta.mean():+.8f}")
    prior = args.runs/"dcn-diagnostics-20261201/dcn-length-rule/report.json"
    common = json.loads(prior.read_text(encoding="utf-8"))
    test = submission(args) if absolute["length-rule"]["ndcg"] > absolute["fixed-15"]["ndcg"] else None
    report(args, [row for row in common["models"] if row["model"] != "0% DCN"],
           train_feeds=SIZE, reserve_feeds=RESERVE, reserve_feeds_with_20pct=data.filter(eligible)["feed_id"].n_unique(),
           reserve_timestamps=[reserve["timestamp"].min(), reserve["timestamp"].max()],
           dcn_training_timestamps=training_period, dcn_epoch=epoch, qsm_stats_cutoff=cutoff,
           reserve_qsm_dcn=absolute, reserve_paired_bootstrap=paired_interval(delta, users["user_id"].to_numpy()),
           reserve_delta_by_positions=dict(zip(("1–3", "4–10", "11+"), bands.mean(axis=0).tolist(), strict=True)),
           submission=test)
