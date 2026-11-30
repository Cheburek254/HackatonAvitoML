# dcn-length-reserve

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py dcn-length-reserve --data C:/study/AvitoData/competition --output runs/avito-real/dcn-reserve-20261201 --gpu 0
```

```json
{
  "complete": true,
  "val_feeds": 14423,
  "tuning_cutoff_timestamp": 1790107648,
  "models": [
    {
      "model": "DCN \u043f\u043e \u0434\u043b\u0438\u043d\u0435",
      "val": {
        "ndcg": 0.37543005337921165,
        "ndcg_at_10": 0.24941883760541914,
        "ndcg_at_30": 0.31744215507545404
      },
      "tuning": {
        "ndcg": 0.37349060931988026,
        "ndcg_at_10": 0.248750727676209,
        "ndcg_at_30": 0.3152986062553706
      },
      "holdout": {
        "ndcg": 0.377412185328251,
        "ndcg_at_10": 0.2501016528842709,
        "ndcg_at_30": 0.31963288420744884
      },
      "holdout_by_history": {
        "empty": 0.40180082782477433,
        "short": 0.38329501595543747,
        "long": 0.37667273740480184
      }
    },
    {
      "model": "15% DCN",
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
  "train_feeds": 200000,
  "reserve_feeds": 30000,
  "reserve_feeds_with_20pct": 3433,
  "reserve_timestamps": [
    1789843200,
    1789851648
  ],
  "dcn_training_timestamps": [
    1789707648,
    1789772928
  ],
  "dcn_epoch": 3,
  "qsm_stats_cutoff": 1789689600,
  "reserve_qsm_dcn": {
    "fixed-15": {
      "ndcg": 0.38215183521157386,
      "ndcg_at_10": 0.24941786401480653,
      "ndcg_at_30": 0.32162988684184807
    },
    "length-rule": {
      "ndcg": 0.3821713342157108,
      "ndcg_at_10": 0.24947511692442556,
      "ndcg_at_30": 0.3216851359445799
    }
  },
  "reserve_paired_bootstrap": {
    "delta": 1.949900413802066e-05,
    "ci95": [
      -3.2112646769315507e-05,
      7.287540120299843e-05
    ],
    "user_clusters": 29773,
    "resamples": 2000
  },
  "reserve_delta_by_positions": {
    "1\u20133": -3.5691102962275866e-05,
    "4\u201310": 9.318963741940906e-05,
    "11+": -3.799953031911251e-05
  },
  "submission": {
    "file": "submission.parquet",
    "sha256": "0918f8471b8ffd91595681b8121464d267a666f4e48e85e6142845d632b68ba6",
    "candidates": 2904806,
    "feeds": 28595,
    "feeds_with_20pct": 3659
  }
}
```
