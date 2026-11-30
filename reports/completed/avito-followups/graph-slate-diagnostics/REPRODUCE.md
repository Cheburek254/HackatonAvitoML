# graph-slate-diagnostics

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2. Подтянуть объединённые прогнозы v3-qsm-full для full-qsm-blend. Для qsm-graph-200k сначала выполнить graph-history-200k в том же каталоге. Графовые профили и промежуточные прогнозы пересобираются из исходного датасета.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py graph-slate-diagnostics --data C:/study/AvitoData/competition --output runs/avito-real/graph-followups-20261130 --gpu 0
```

```json
{
  "complete": true,
  "val_feeds": 14423,
  "tuning_cutoff_timestamp": 1790107648,
  "models": [
    {
      "model": "edg4rec-fixed-10pct",
      "val": {
        "ndcg": 0.37613797449227176,
        "ndcg_at_10": 0.2503359596840179,
        "ndcg_at_30": 0.31828049827244925
      },
      "tuning": {
        "ndcg": 0.37397951658845396,
        "ndcg_at_10": 0.24932962189015845,
        "ndcg_at_30": 0.31603042170792917
      },
      "holdout": {
        "ndcg": 0.3783439408624963,
        "ndcg_at_10": 0.2513644473494247,
        "ndcg_at_30": 0.3205800998644111
      },
      "holdout_by_history": {
        "empty": 0.40723570673647375,
        "short": 0.38589474683799174,
        "long": 0.3774295408074627
      }
    },
    {
      "model": "fixed-control",
      "val": {
        "ndcg": 0.37531542907485693,
        "ndcg_at_10": 0.24932155119265084,
        "ndcg_at_30": 0.3173679138702578
      },
      "tuning": {
        "ndcg": 0.37334873504928495,
        "ndcg_at_10": 0.24858718063579166,
        "ndcg_at_30": 0.31530227373918096
      },
      "holdout": {
        "ndcg": 0.377325410772094,
        "ndcg_at_10": 0.25007208552036825,
        "ndcg_at_30": 0.3194790195138381
      },
      "holdout_by_history": {
        "empty": 0.4013555190077059,
        "short": 0.3831962301546448,
        "long": 0.37659191523541385
      }
    }
  ],
  "weight": 0.1,
  "by_split_and_coverage": {
    "early-1": [
      {
        "supported_candidates": "0\u20131",
        "feeds": 475,
        "base_ndcg": 0.5552589882465372,
        "graph_ndcg": 0.5552589882465372,
        "delta": 0.0,
        "contribution": 0.0,
        "positives_entering_top10": 0,
        "positives_leaving_top10": 0
      },
      {
        "supported_candidates": "2\u20134",
        "feeds": 726,
        "base_ndcg": 0.47339869370435966,
        "graph_ndcg": 0.4728846595701333,
        "delta": -0.0005140341342263488,
        "contribution": -0.00010263717861615216,
        "positives_entering_top10": 2,
        "positives_leaving_top10": 5
      },
      {
        "supported_candidates": "5+",
        "feeds": 2435,
        "base_ndcg": 0.31420666909307887,
        "graph_ndcg": 0.3143434399380236,
        "delta": 0.00013677084494473357,
        "contribution": 9.15943364797652e-05,
        "positives_entering_top10": 42,
        "positives_leaving_top10": 36
      }
    ],
    "early-2": [
      {
        "supported_candidates": "0\u20131",
        "feeds": 474,
        "base_ndcg": 0.5763614297346296,
        "graph_ndcg": 0.5763614297346296,
        "delta": 0.0,
        "contribution": 0.0,
        "positives_entering_top10": 0,
        "positives_leaving_top10": 0
      },
      {
        "supported_candidates": "2\u20134",
        "feeds": 703,
        "base_ndcg": 0.4505278898845326,
        "graph_ndcg": 0.45304001388371923,
        "delta": 0.002512123999186655,
        "contribution": 0.00048331230745161973,
        "positives_entering_top10": 2,
        "positives_leaving_top10": 3
      },
      {
        "supported_candidates": "5+",
        "feeds": 2477,
        "base_ndcg": 0.30652690510219843,
        "graph_ndcg": 0.307686584562481,
        "delta": 0.0011596794602825589,
        "contribution": 0.0007861319165626432,
        "positives_entering_top10": 37,
        "positives_leaving_top10": 39
      }
    ],
    "late": [
      {
        "supported_candidates": "0\u20131",
        "feeds": 1002,
        "base_ndcg": 0.5581093542342902,
        "graph_ndcg": 0.5581093542342902,
        "delta": 0.0,
        "contribution": 0.0,
        "positives_entering_top10": 0,
        "positives_leaving_top10": 0
      },
      {
        "supported_candidates": "2\u20134",
        "feeds": 1487,
        "base_ndcg": 0.45326688662399606,
        "graph_ndcg": 0.45771540793221527,
        "delta": 0.004448521308219211,
        "contribution": 0.0009273729406031076,
        "positives_entering_top10": 9,
        "positives_leaving_top10": 10
      },
      {
        "supported_candidates": "5+",
        "feeds": 4644,
        "base_ndcg": 0.31400273938086215,
        "graph_ndcg": 0.3141427531512154,
        "delta": 0.00014001377035327556,
        "contribution": 9.11571497996091e-05,
        "positives_entering_top10": 72,
        "positives_leaving_top10": 65
      }
    ]
  },
  "holdout_paired_bootstrap": {
    "delta": 0.00101853005580743,
    "ci95": [
      -0.00015498973869048607,
      0.002191871568527593
    ],
    "user_clusters": 7126,
    "resamples": 2000
  }
}
```
