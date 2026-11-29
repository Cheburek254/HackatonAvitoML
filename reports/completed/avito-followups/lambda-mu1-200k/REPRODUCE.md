# lambda-mu1-200k

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py lambda-mu1-200k --data C:/study/AvitoData/competition --output runs/avito-real/qsm-followups-20261129 --gpu 0
```

```json
{
  "complete": true,
  "val_feeds": 14423,
  "tuning_cutoff_timestamp": 1790107648,
  "models": [
    {
      "model": "lambda-mu1-200k-in-blend",
      "val": {
        "ndcg": 0.37535259385775643,
        "ndcg_at_10": 0.2494301551427828,
        "ndcg_at_30": 0.3173464303275248
      },
      "tuning": {
        "ndcg": 0.3733289723965149,
        "ndcg_at_10": 0.2485752701327999,
        "ndcg_at_30": 0.3151783164831032
      },
      "holdout": {
        "ndcg": 0.3774207559848315,
        "ndcg_at_10": 0.2503038564918482,
        "ndcg_at_30": 0.3195622651692397
      },
      "holdout_by_history": {
        "empty": 0.4015157133924322,
        "short": 0.3845906695715665,
        "long": 0.37660053434327967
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
    },
    {
      "model": "lambda-mu1-200k-epoch2",
      "val": {
        "ndcg": 0.36630868545084666,
        "ndcg_at_10": 0.23743064971212952,
        "ndcg_at_30": 0.3069858186883413
      },
      "tuning": {
        "ndcg": 0.3640619496354208,
        "ndcg_at_10": 0.23527438798368827,
        "ndcg_at_30": 0.3041172717673427
      },
      "holdout": {
        "ndcg": 0.36860487276255605,
        "ndcg_at_10": 0.23963437156835285,
        "ndcg_at_30": 0.30991750340083307
      },
      "holdout_by_history": {
        "empty": 0.38248892505457055,
        "short": 0.3714848909251854,
        "long": 0.36821488898693694
      }
    }
  ],
  "train_feeds": 200000,
  "epochs": 2,
  "epoch_seconds": [
    2684.14,
    1882.83
  ],
  "periods": [
    {
      "feeds": 200000,
      "past_stats_feeds": 2929897,
      "first_timestamp": 1789773056,
      "last_timestamp": 1789851648
    }
  ],
  "selected": {
    "epoch": 1,
    "weight": 0.0,
    "early_ndcg": [
      0.3774831436435982,
      0.36923469299977935
    ],
    "min_gain": 0.0
  },
  "challenger": {
    "epoch": 2,
    "weight": 0.5,
    "early_ndcg": [
      0.3774351093349327,
      0.36924306273366375
    ],
    "min_gain": -4.803430866551217e-05
  },
  "early_trials": [
    {
      "epoch": 1,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 1,
      "weight": 0.25,
      "early_ndcg": [
        0.377357043024289,
        0.36925558609352643
      ],
      "min_gain": -0.00012610061930917738
    },
    {
      "epoch": 1,
      "weight": 0.5,
      "early_ndcg": [
        0.3772763410461653,
        0.36923898241554104
      ],
      "min_gain": -0.00020680259743288687
    },
    {
      "epoch": 1,
      "weight": 1.0,
      "early_ndcg": [
        0.3770635962354839,
        0.3692287563366293
      ],
      "min_gain": -0.0004195474081142847
    },
    {
      "epoch": 2,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 2,
      "weight": 0.25,
      "early_ndcg": [
        0.37735612578948174,
        0.3691705861698437
      ],
      "min_gain": -0.00012701785411645128
    },
    {
      "epoch": 2,
      "weight": 0.5,
      "early_ndcg": [
        0.3774351093349327,
        0.36924306273366375
      ],
      "min_gain": -4.803430866551217e-05
    },
    {
      "epoch": 2,
      "weight": 1.0,
      "early_ndcg": [
        0.37689722690875044,
        0.3691356255559707
      ],
      "min_gain": -0.0005859167348477579
    }
  ],
  "split1_end": 1790073856,
  "holdout_feeds": 7133,
  "holdout_paired_bootstrap": {
    "delta": 9.53451665942204e-05,
    "ci95": [
      -8.36153222175876e-05,
      0.0003080875827133732
    ],
    "user_clusters": 7126,
    "resamples": 2000
  },
  "holdout_by_positive_count": {
    "control": {
      "one": 0.3723576597616689,
      "multiple": 0.3918918207084175
    },
    "lambda-mu1-200k": {
      "one": 0.37246960247409344,
      "multiple": 0.3919384988313901
    }
  },
  "peak_cuda_mib": 171.5908203125,
  "mu": 1.0,
  "sigma": 1.0,
  "cosine_horizon_epochs": 6
}
```
