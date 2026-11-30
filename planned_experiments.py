"""Run the remaining Avito comparisons sequentially after Kirill's team shards."""

import argparse
import ctypes
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np
import polars as pl

from evaluation import attach_scores, ndcg, zscore
from local_hypotheses import CONFIRM, EARLY, blend, metrics, report, xl_pair_signals
from training_queue import ROOT, atomic_text, keep_awake, note
from v4_followup import EARLY_SPLIT, LATE_SPLIT, SEED, SIZE, VARIANT, adaptation_data, init_neural, scores_into, write_scores


ROUND = "avito-followups"
BASELINE = 0.377325410772094
STAGES = ("lambda-mu1-200k", "hybrid-pairwise-ce-200k", "dcn-second-period-200k",
          "qsm-distillation-200k", "softmax-temperature-200k", "item-knn-200k", "sorting-loss-benchmark",
          "neural-ndcg-tuned-200k", "diffsort-200k")
SORTING_STAGES = STAGES[-2:]
EXTRA_STAGES = ("softmax-gumbel-200k", "xe-ndcg-200k")
GRAPH_STAGES = ("graph-slate-diagnostics", "full-qsm-blend", "graph-history-200k", "qsm-graph-200k", "graph-gate-reserve")
BLEND_STAGE = "joint-blend-weights-27"
DCN_DIAGNOSTICS = "dcn-slate-diagnostics"
DCN_LENGTH_RULE = "dcn-length-rule"
DCN_RESERVE = "dcn-length-reserve"
QSM_PARTS = (1, 4, 7, 10, 13, 16, 19)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def context(args):
    from dcn_attention import score_mix

    frame = blend(xl_pair_signals(args), pl.col("gru_with_xl")).rename({"score": "control"})
    frame = scores_into(frame, args.runs/"dcn-v2-vs-mlp-200k/dcn-v2-val.parquet", "baseline_dcn")
    control = score_mix(frame, 0.)
    if abs(ndcg(control.filter(pl.col("timestamp") >= LATE_SPLIT))["ndcg"] - BASELINE) > 1e-8:
        raise ValueError("Validation did not reproduce the 0.377325 control")
    return frame, control


def paired_delta(args, control, challenger):
    from ensemble import Slates
    from pair_blend import paired_interval

    late = pl.col("timestamp") >= LATE_SPLIT
    users = (pl.scan_parquet(str(args.data/"val/impressions/part-*.parquet")).filter(late)
             .select("feed_id", "user_id").sort("feed_id").collect())
    values = []
    for data in (control, challenger):
        slates = Slates(data.filter(late), "cpu")
        if not np.array_equal(slates.frame["feed_id"].unique(maintain_order=True).to_numpy(), users["feed_id"].to_numpy()):
            raise ValueError("Unexpected late validation feed IDs")
        values.append(slates.per_feed_ndcg(slates.pack("score")).numpy().astype(np.float64))
    return paired_interval(values[1]-values[0], users["user_id"].to_numpy())


def trials_for(data, mix, reference, weights, **settings):
    folds = [data.filter(mask) for mask in (EARLY, CONFIRM)]
    trials = []
    for weight in weights:
        values = [float(ndcg(mix(fold, weight))["ndcg"]) for fold in folds]
        gain = min(x-y for x, y in zip(values, reference, strict=True))
        trials.append(dict(weight=weight, early_ndcg=values, min_gain=gain, **settings))
    return trials


def joint_blend_weights(args):
    import torch

    torch.set_num_threads(4)
    start = perf_counter()
    frame, control = context(args)
    anchor = (.15, .15, 0.)
    early_fit, early_confirm = (frame.filter(mask) for mask in (EARLY, CONFIRM))

    def mix(data, dcn, robust, gru_delta):
        v4 = (pl.col("v4") + gru_delta*(pl.col("gru_with_xl") - pl.col("qsm"))).cast(pl.Float32)
        data = data.with_columns(v4.alias("joint_v4"))
        intermediate = ((1-robust)*zscore("joint_v4") + robust*pl.col("rob")).cast(pl.Float32)
        data = data.with_columns(intermediate.alias("joint_control"))
        return data.with_columns(((1-dcn)*zscore("joint_control") + dcn*pl.col("baseline_dcn")).alias("score"))

    rebuilt = mix(frame, *anchor)
    if not np.array_equal(rebuilt["score"].to_numpy(), control["score"].to_numpy()):
        raise ValueError("Joint weight grid did not reproduce the control scores")

    weights = (.10, .15, .20)
    trials = []
    for dcn, robust, gru_delta in product(weights, weights, (-.05, 0., .05)):
        parameters = (dcn, robust, gru_delta)
        fit = ndcg(mix(early_fit, *parameters))["ndcg"]
        trials.append(dict(dcn=dcn, robust=robust, gru_delta=gru_delta, early_fit=fit))
    baseline_trial = next(row for row in trials if (row["dcn"], row["robust"], row["gru_delta"]) == anchor)
    winner = max(trials, key=lambda row: (row["early_fit"], row is baseline_trial))
    final = mix(frame, winner["dcn"], winner["robust"], winner["gru_delta"])
    early_reference = ndcg(mix(early_confirm, *anchor))["ndcg"]
    early_result = ndcg(final.filter(CONFIRM))["ndcg"]
    report(args, [metrics(control, "fixed-control"), metrics(final, BLEND_STAGE)], trials=trials,
           selection=dict(early_fit_feeds=early_fit["feed_id"].n_unique(), early_confirm_feeds=early_confirm["feed_id"].n_unique(),
                          cutoffs=[EARLY_SPLIT, LATE_SPLIT], winner=winner, baseline_early_fit=baseline_trial["early_fit"],
                          winner_early_confirm=early_result, baseline_early_confirm=early_reference,
                          confirmed=bool(early_result > early_reference)),
           holdout_feeds=control.filter(pl.col("timestamp") >= LATE_SPLIT)["feed_id"].n_unique(),
           holdout_paired_bootstrap=paired_delta(args, control, final), seconds=round(perf_counter()-start, 2))
    note(f"Evaluated {len(trials)} recipes. Early-fit winner={winner}, confirmation gain={early_result-early_reference:+.8f}")


def dcn_second(args, neural, torch):
    from torch.utils.data import Subset
    from dcn_attention import score_mix
    from dcn_compare import BATCH_SIZE, EPOCHS, Ranker, read_epoch, train_epoch
    from gru_remaining import validate

    frame, control = context(args)
    reference = [ndcg(control.filter(mask))["ndcg"] for mask in (EARLY, CONFIRM)]
    early = frame.filter(pl.col("timestamp") < LATE_SPLIT)
    first = pl.read_parquet(args.previous/"train-feeds.parquet")
    fit, selection, stats_feeds = adaptation_data(args, neural, args.prior/"period/train-feeds.parquet",
                                                  before=first["timestamp"].min())
    if first.join(selection, on="feed_id", how="semi").height:
        raise ValueError("Second DCN period overlaps the original DCN training")
    selection.write_parquet(args.folder/"train-feeds.parquet")
    val = validate(neural, args)
    early_indices = np.flatnonzero(val.feeds["timestamp"].to_numpy() < LATE_SPLIT).tolist()
    train = neural.loader(fit, BATCH_SIZE, shuffle=True, prefetch=True)
    tune = neural.loader(Subset(val, early_indices), BATCH_SIZE, prefetch=True)
    model = Ranker("dcn-v2").cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS*len(train))
    trials, times = [], []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, EPOCHS+1):
        path = args.folder/f"epoch-{epoch}.pt"
        fit.feeds.rng = np.random.default_rng(SEED+epoch)
        if path.is_file():
            state = read_epoch(path)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            torch.set_rng_state(state["rng_cpu"])
            torch.cuda.set_rng_state(state["rng_cuda"])
            trials, times = state["trials"], state["times"]
            note(f"Reused epoch {epoch}")
            continue
        times.append(train_epoch(neural, {"dcn-v2": model}, {"dcn-v2": optimizer}, {"dcn-v2": schedule},
                                 train, epoch, label="dcn-v2"))
        predictions = neural.scores(model, tune, "cuda")
        scored = attach_scores(early, predictions).with_columns(zscore("score").alias("new_z"))
        trials.extend(trials_for(scored, score_mix, reference, (0., .25, .5, 1.), epoch=epoch))
        temporary = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), trials=trials, times=times), temporary)
        temporary.replace(path)
    selected = max(trials, key=lambda row: row["min_gain"])
    challenger = max((row for row in trials if row["weight"]), key=lambda row: row["min_gain"])
    state = read_epoch(args.folder/f"epoch-{challenger['epoch']}.pt")
    model.load_state_dict(state["model"])
    predictions = neural.scores(model, neural.loader(val, BATCH_SIZE, prefetch=True), "cuda")
    write_scores(predictions, args.folder/"val_predictions.parquet")
    torch.save(dict(name="dcn-v2", state_dict={k: v.cpu() for k, v in state["model"].items()},
                    epoch=challenger["epoch"], share=challenger["weight"]), args.folder/"model.pt")
    raw = attach_scores(frame, predictions).with_columns(zscore("score").alias("new_z"))
    result = score_mix(raw, challenger["weight"])
    report(args, [metrics(control, "fixed-control"), metrics(result, "second-period-dcn-in-blend"),
                  metrics(raw, "second-period-dcn-standalone")], train_feeds=SIZE, epochs=EPOCHS,
           early_trials=trials, selected=selected, challenger=challenger, epoch_seconds=times,
           holdout_paired_bootstrap=paired_delta(args, control, result), past_stats_feeds=stats_feeds,
           train_timestamps=[selection["timestamp"].min(), selection["timestamp"].max()],
           peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)


def compare_graph(args):
    from planned_data import item_knn

    _, control = context(args)
    cache = args.folder/"val_predictions.parquet"
    sources = {"item-knn": pl.read_parquet(cache) if cache.is_file() else item_knn(args),
               "edg4rec": pl.read_parquet(args.runs/"v4-extensions-200k/edg4rec/val_predictions.parquet")}
    reference = [ndcg(control.filter(mask))["ndcg"] for mask in (EARLY, CONFIRM)]
    rows, trials, chosen, intervals = [metrics(control, "fixed-control")], {}, {}, {}
    for name, predictions in sources.items():
        raw = attach_scores(control.rename({"score": "baseline"}), predictions)
        raw = raw.join(predictions.select("feed_id", "item_id", "supported"), on=["feed_id", "item_id"], validate="1:1")
        data = raw.with_columns(pl.when("supported").then(pl.col("score")).alias("signal"))
        data = data.with_columns(zscore("signal").fill_null(0).alias("signal"))

        def mix(frame, weight):
            return frame.with_columns(((1-weight)*pl.col("baseline") + weight*pl.col("signal")).alias("score"))

        trials[name] = trials_for(data, mix, reference, (0., .025, .05, .1))
        selected = max(trials[name], key=lambda row: row["min_gain"])
        challenger = max((row for row in trials[name] if row["weight"]), key=lambda row: row["min_gain"])
        chosen[name] = {"selected": selected, "challenger": challenger, "coverage": float(raw["supported"].mean())}
        result = mix(data, challenger["weight"])
        rows.extend((metrics(result, f"{name}-in-blend"), metrics(raw, f"{name}-standalone")))
        intervals[name] = paired_delta(args, control, result)
    report(args, rows, train_feeds=SIZE, iterations=200, selected=chosen, early_trials=trials,
           holdout_paired_bootstrap=intervals)


def run_stage(args):
    if args.stage == DCN_RESERVE:
        from dcn_reserve import run

        run(args)
        return
    if args.stage == DCN_LENGTH_RULE:
        from dcn_diagnostics import length_rule

        length_rule(args)
        return
    if args.stage == DCN_DIAGNOSTICS:
        from dcn_diagnostics import run

        run(args)
        return
    if args.stage == BLEND_STAGE:
        joint_blend_weights(args)
        return
    if args.stage in GRAPH_STAGES:
        from graph_followups import run

        run(args)
        return
    import torch
    from gru_remaining import fit_new, gumbel_softmax_ce, ndcg_loss2pp, softmax_ce, xe_ndcg
    from planned_data import TeacherDataset, teacher
    from sorting_losses import benchmark, candidates

    if args.stage == "sorting-loss-benchmark":
        benchmark(args)
        return
    neural, _ = init_neural(args)
    if args.stage == "dcn-second-period-200k":
        dcn_second(args, neural, torch)
        return
    if args.stage == "item-knn-200k":
        compare_graph(args)
        return

    pairwise = partial(neural.loss_for, VARIANT)
    prepare = None
    epochs = 6
    if args.stage == "lambda-mu1-200k":
        loss, epochs, settings = partial(ndcg_loss2pp, mu=1.), 2, dict(mu=1., sigma=1., cosine_horizon_epochs=6)
    elif args.stage == "hybrid-pairwise-ce-200k":
        def loss(scores, target, padding):
            return pairwise(scores, target, padding) + .003*softmax_ce(scores, target, padding)
        settings = dict(ce_coefficient=.003, temperature=1.)
    elif args.stage == "qsm-distillation-200k":
        scores_path = args.folder/"teacher_predictions.parquet"
        metadata = args.folder/"teacher.json"
        if not scores_path.is_file() or not metadata.is_file():
            teacher(args)
        prepare = partial(TeacherDataset, scores=scores_path)

        def loss(scores, target, padding):
            teacher_scores = target[..., 1].masked_fill(padding, 0)
            mean = teacher_scores.sum(1, keepdim=True) / (~padding).sum(1, keepdim=True).clamp_min(1)
            scale = ((teacher_scores-mean).masked_fill(padding, 0).square().sum(1, keepdim=True) /
                     (~padding).sum(1, keepdim=True).clamp_min(1)).sqrt().clamp_min(1e-6)
            teacher_log = ((teacher_scores-mean)/scale).masked_fill(padding, -1e9).log_softmax(1).masked_fill(padding, 0)
            student_log = scores.masked_fill(padding, -1e9).log_softmax(1).masked_fill(padding, 0)
            distillation = (teacher_log.exp()*(teacher_log-student_log)).sum(1).mean()
            return pairwise(scores, target[..., 0], padding) + .02*distillation
        settings = dict(distillation_coefficient=.02, temperature=1., teacher=json.loads(metadata.read_text(encoding="utf-8")))
    elif args.stage == "softmax-temperature-200k":
        def loss(scores, target, padding):
            return softmax_ce(scores/.7, target, padding)
        settings = dict(temperature=.7)
    elif args.stage == "softmax-gumbel-200k":
        loss, settings = gumbel_softmax_ce, dict(gumbel_scale=.1, temperature=1.)
    elif args.stage == "xe-ndcg-200k":
        loss, settings = xe_ndcg, dict(gamma="uniform [0, 1)", objective_reference="https://arxiv.org/abs/1911.09798")
    else:
        choices = json.loads((args.output/"sorting-loss-benchmark/report.json").read_text(encoding="utf-8"))
        name = choices["selected_neural_ndcg"] if args.stage.startswith("neural-ndcg") else "diffsort"
        if name is None or (name == "diffsort" and not choices["diffsort_accepted"]):
            raise ValueError("Sorting benchmark did not approve this training configuration")
        loss, settings = candidates()[name], dict(sorting_configuration=name)
    fit_new(args, neural, loss=loss, epochs=epochs, prepare=prepare, settings=settings)


def path_ready(output, part):
    folder = output/"parts"/f"part-{part:03d}"/"fit"
    report_path = folder/"report.json"
    model = folder/"din-events-v3-qsm"
    return ((model/"test_predictions.parquet").is_file() and (model/"val_predictions.parquet").is_file()
            and report_path.is_file() and json.loads(report_path.read_text(encoding="utf-8")).get("complete", False))


def process_is_alive(pid_file):
    if sys.platform != "win32":
        return True
    from ctypes import wintypes

    pid = int(pid_file.read_text(encoding="utf-8"))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258
    finally:
        kernel.CloseHandle(handle)


def close_dashboard(watch, relative_to=None):
    if sys.platform != "win32":
        return
    code = """
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
      Where-Object { $_.CommandLine -match 'dashboard[.]py' -and (
        $_.CommandLine.Contains($env:AVITO_DONE_WATCH) -or
        ($env:AVITO_DONE_WATCH_REL -and $_.CommandLine.Contains($env:AVITO_DONE_WATCH_REL))) } |
      ForEach-Object {
        $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
        if ($p -and $p.MainWindowHandle -ne 0 -and $p.CloseMainWindow()) { $null = $p.WaitForExit(5000) }
      }
    """
    try:
        alternate = os.path.relpath(watch, relative_to) if relative_to else ""
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", code], check=True, timeout=15,
                       env=dict(os.environ, AVITO_DONE_WATCH=str(watch), AVITO_DONE_WATCH_REL=alternate),
                       creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as error:
        note(f"Could not close dashboard: {error}")


def retry_team_reports(args, team_source):
    from team_reports import git, publish

    try:
        team_round = "v3-qsm-full"
        prefix = f"refs/heads/team-reports/{team_round}/"
        remote = git(ROOT, "ls-remote", "--heads", "origin", prefix + "part-*").stdout
        available = {line.split()[-1] for line in remote.splitlines()}
        for part in QSM_PARTS:
            name = f"part-{part:03d}"
            if prefix+name not in available:
                revision = git(team_source, "rev-parse", "HEAD").stdout.strip()
                publish(team_round, name, args.team_output/"parts"/name/"fit/report.json",
                        revision=revision, extra={"Участник": "kirill", "Часть": f"{part} / 21"})
        return True
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        note(f"Team reports will retry: {error}")
        return False


def publish_pending(args, pending):
    from team_reports import publish

    for name in tuple(pending):
        folder = args.output/name
        receipt = folder/"published.status"
        if receipt.is_file():
            pending.remove(name)
            continue
        result = folder/"report.json"
        checkpoints = [file.name for file in sorted(folder.glob("*.cbm"))]
        if (folder/"model.pt").is_file():
            checkpoints.append("model.pt")
        instructions = folder/"REPRODUCE.md"
        prerequisites = (" Подтянуть объединённые прогнозы v3-qsm-full для full-qsm-blend. "
                         "Для qsm-graph-200k сначала выполнить graph-history-200k в том же каталоге. "
                         "Для graph-gate-reserve нужны результаты graph-history-200k и qsm-graph-200k из того же каталога. "
                         "Графовые профили и промежуточные прогнозы пересобираются из исходного датасета."
                         if name in GRAPH_STAGES else "")
        atomic_text(instructions, f"# {name}\n\nНужны рабочая копия V4 b47fdcb, локальные артефакты V4, "
                    f"robust, двух частей XL и обычного DCN-V2.{prerequisites}\n\n"
                    f"```powershell\n.\\.venv\\Scripts\\python.exe planned_experiments.py {name} "
                    f"--data C:/study/AvitoData/competition --output runs/avito-real/{args.output.name} --gpu 0\n```\n\n"
                    "```json\n"+result.read_text(encoding="utf-8")+"\n```\n")
        try:
            publish(ROUND, name, result, revision=args.revision, checkpoints=checkpoints, instructions=instructions)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            note(f"Report {name} will retry: {error}")
            break
        else:
            pending.remove(name)
            atomic_text(receipt, "0")


def queue(args):
    if sys.platform == "win32":
        import msvcrt
    lock = (args.output/"queue.lock").open("a+b")
    with lock:
        if sys.platform == "win32":
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        (args.output/"training.status").unlink(missing_ok=True)
        (args.output/"queue-result.json").unlink(missing_ok=True)
        supervise(args)


def wait_for_qsm(args):
    note(f"Waiting for Kirill's seven QSM parts, AC idle-sleep prevention active={keep_awake()}")
    previous = None
    while True:
        remaining = [part for part in QSM_PARTS if not path_ready(args.team_output, part)]
        if remaining != previous:
            note(f"Waiting for QSM parts: {remaining}")
            previous = remaining
        if not remaining:
            break
        if not process_is_alive(args.team_output/"team.pid"):
            raise RuntimeError(f"QSM exited before finishing local parts {remaining}; inspect team.err.log")
        keep_awake()
        sleep(15)


def wait_for_queue(previous):
    status = previous/"training.status"
    note(f"Waiting for {previous.name} to release the GPU, AC idle-sleep prevention active={keep_awake()}")
    while not status.is_file():
        if not process_is_alive(previous/"queue.pid") and not status.is_file():
            raise RuntimeError(f"{previous.name} exited without a training status; inspect its queue log")
        keep_awake()
        sleep(15)
    note(f"Prior queue released the GPU with status {status.read_text(encoding='utf-8').strip()}")


def supervise(args):
    watch = args.output/"watch.json"
    team_source = args.runs/"v3-robust-worktree"
    stages = GRAPH_STAGES if args.graph_queue else EXTRA_STAGES if args.after else STAGES
    dependency = ({"after": str(args.after)} if args.after else
                  {"qsm_parts": QSM_PARTS, "qsm_output": str(args.team_output)})
    atomic_text(args.output/"queue-plan.json", json.dumps(dict(stages=stages, report_round=ROUND,
                revision=args.revision, **dependency), indent=2))
    if not args.graph_queue:
        if args.after:
            wait_for_queue(args.after)
            close_dashboard(args.after/"watch.json")
        else:
            wait_for_qsm(args)
            close_dashboard(args.team_output/"watch.json", relative_to=team_source)
        subprocess.Popen([sys.executable, str(ROOT/"dashboard.py"), "--watch", str(watch)], cwd=ROOT, creationflags=NO_WINDOW)
    team_reports_ready = bool(args.after)
    pending, failures, skipped = [], [], []
    for name in stages:
        folder = args.output/name
        folder.mkdir(exist_ok=True)
        log, status, result = (folder/file for file in ("train.log", "run.status", "report.json"))
        gpu_stages = GRAPH_STAGES[2:4]
        if args.graph_queue and name == gpu_stages[0] and any(
                not (args.output/stage/"report.json").is_file() for stage in gpu_stages):
            wait_for_queue(args.after)
            close_dashboard(args.after/"watch.json")
            subprocess.Popen([sys.executable, str(ROOT/"dashboard.py"), "--watch", str(watch)], cwd=ROOT, creationflags=NO_WINDOW)
        if name in SORTING_STAGES and not result.is_file():
            bench = args.output/"sorting-loss-benchmark/report.json"
            choices = json.loads(bench.read_text(encoding="utf-8")) if bench.is_file() else {}
            accepted = choices.get("selected_neural_ndcg" if name == SORTING_STAGES[0] else "diffsort_accepted")
            if not accepted:
                skipped.append(name)
                note(f"Skipping {name}: sorting benchmark did not approve training")
                continue
        if not result.is_file():
            status.unlink(missing_ok=True)
            epochs = 2 if name == STAGES[0] else 5 if name.startswith("dcn-") else 6
            label = "dcn-v2" if name.startswith("dcn-") else VARIANT
            if name in GRAPH_STAGES:
                label = "din-events-v3-qsm" if name == GRAPH_STAGES[3] else "edg4rec"
                epochs = 1
            iterations = {"item-knn-200k": 200, GRAPH_STAGES[2]: 200, GRAPH_STAGES[3]: 800}.get(name, 1)
            if not args.graph_queue or name in gpu_stages:
                atomic_text(watch, json.dumps(dict(report=str(result), log=str(log), status=str(status), data=str(args.data),
                            models=[label], iterations=iterations, epochs=epochs, label=name)))
            command = [sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()), name, "--data", str(args.data),
                       "--output", str(args.output), "--runs", str(args.runs), "--team-output", str(args.team_output), "--gpu", args.gpu]
            start = perf_counter()
            note(f"Starting {name}")
            with log.open("ab") as stream, subprocess.Popen(command, cwd=ROOT, stdout=stream,
                    stderr=subprocess.STDOUT, creationflags=NO_WINDOW) as child:
                while child.poll() is None:
                    keep_awake()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        pass
                code = child.returncode or int(not result.is_file())
            atomic_text(status, str(code))
            note(f"{name} finished in {perf_counter()-start:.0f}s, exit={code}")
            if code:
                failures.append(name)
                continue
        if not (folder/"published.status").is_file():
            pending.append(name)
        keep_awake()
        publish_pending(args, pending)
        if not team_reports_ready:
            team_reports_ready = retry_team_reports(args, team_source)
    atomic_text(args.output/"training.status", str(int(bool(failures))))
    if not failures and watch.is_file():
        close_dashboard(watch)
    while pending or not team_reports_ready:
        for _ in range(8):
            keep_awake()
            sleep(15)
        publish_pending(args, pending)
        if not team_reports_ready:
            team_reports_ready = retry_team_reports(args, team_source)
    atomic_text(args.output/"queue-result.json", json.dumps(dict(failed=failures, skipped=skipped), indent=2))
    if failures:
        raise RuntimeError(f"Failed stages: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("queue", *STAGES, *EXTRA_STAGES, *GRAPH_STAGES, BLEND_STAGE,
                                          DCN_DIAGNOSTICS, DCN_LENGTH_RULE, DCN_RESERVE))
    parser.add_argument("--data", required=True, type=lambda raw: Path(raw).resolve())
    parser.add_argument("--output", required=True, type=lambda raw: Path(raw).resolve())
    parser.add_argument("--runs", default=ROOT/"runs/avito-real", type=lambda raw: Path(raw).resolve())
    parser.add_argument("--team-output", default=ROOT/"runs/v3-qsm-full", type=lambda raw: Path(raw).resolve())
    parser.add_argument("--after", type=lambda raw: Path(raw).resolve(), help="Append the extra losses after this queue")
    parser.add_argument("--graph-queue", action="store_true", help="Run the graph and QSM experiments, waiting for --after before GPU training")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    if args.after and (args.stage != "queue" or args.after == args.output):
        parser.error("--after requires queue mode and a different output directory")
    if args.graph_queue and not args.after:
        parser.error("--graph-queue requires --after")
    args.previous = args.runs/"v4-next-200k/adapt"
    args.prior = args.runs/"local-hypotheses-200k"
    args.reference = args.runs/"valishinqa-v4-repro"
    args.v4_code = args.runs/"valishinqa-v4-worktree"
    args.folder = args.output/args.stage
    args.folder.mkdir(parents=True, exist_ok=True)
    (queue if args.stage == "queue" else run_stage)(args)
