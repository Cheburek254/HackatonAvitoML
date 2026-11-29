# qsm-distillation-200k

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py qsm-distillation-200k --data C:/study/AvitoData/competition --output runs/avito-real/qsm-followups-20261129 --gpu 0
```

```json
{
  "complete": true,
  "val_feeds": 14423,
  "tuning_cutoff_timestamp": 1790107648,
  "models": [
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
      "model": "qsm-distillation-200k-in-blend",
      "val": {
        "ndcg": 0.37520637069132357,
        "ndcg_at_10": 0.249188047065538,
        "ndcg_at_30": 0.317097315156679
      },
      "tuning": {
        "ndcg": 0.3733743845349798,
        "ndcg_at_10": 0.2485257134180895,
        "ndcg_at_30": 0.3151837454123664
      },
      "holdout": {
        "ndcg": 0.37707867954870633,
        "ndcg_at_10": 0.24986495892450425,
        "ndcg_at_30": 0.3190530032873616
      },
      "holdout_by_history": {
        "empty": 0.40172540049117716,
        "short": 0.38255735125564505,
        "long": 0.3763622088801586
      }
    },
    {
      "model": "fresh-pairwise-epoch6",
      "val": {
        "ndcg": 0.3680395345267577,
        "ndcg_at_10": 0.23954408344944492,
        "ndcg_at_30": 0.30914147591465624
      },
      "tuning": {
        "ndcg": 0.3653759166558914,
        "ndcg_at_10": 0.2371157082869463,
        "ndcg_at_30": 0.30578278723422453
      },
      "holdout": {
        "ndcg": 0.37076177962399814,
        "ndcg_at_10": 0.24202590805826688,
        "ndcg_at_30": 0.3125740905901771
      },
      "holdout_by_history": {
        "empty": 0.3800323799389395,
        "short": 0.37473559691999714,
        "long": 0.3703659463354542
      }
    },
    {
      "model": "qsm-distillation-200k-epoch6",
      "val": {
        "ndcg": 0.36769353389067544,
        "ndcg_at_10": 0.23860332689249555,
        "ndcg_at_30": 0.3088830497700292
      },
      "tuning": {
        "ndcg": 0.36539310147794474,
        "ndcg_at_10": 0.23712070072646235,
        "ndcg_at_30": 0.3060395116620114
      },
      "holdout": {
        "ndcg": 0.3700445996818987,
        "ndcg_at_10": 0.24011858621542895,
        "ndcg_at_30": 0.31178917521620614
      },
      "holdout_by_history": {
        "empty": 0.3864034119846106,
        "short": 0.3714791458387734,
        "long": 0.36971446498133215
      }
    }
  ],
  "train_feeds": 200000,
  "epochs": 6,
  "epoch_seconds": [
    2119.45,
    1298.63,
    1509.02,
    1072.86,
    1401.69,
    1419.54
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
    "epoch": 4,
    "weight": 1.0,
    "early_ndcg": [
      0.3774490791313738,
      0.369319762325768
    ],
    "min_gain": -3.4064512224374344e-05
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
        0.3773710929056199,
        0.36912657507709246
      ],
      "min_gain": -0.00011205073797831977
    },
    {
      "epoch": 1,
      "weight": 0.5,
      "early_ndcg": [
        0.37691261207491106,
        0.36905016283869413
      ],
      "min_gain": -0.0005705315686871382
    },
    {
      "epoch": 1,
      "weight": 1.0,
      "early_ndcg": [
        0.3766683753317811,
        0.36911031879271233
      ],
      "min_gain": -0.0008147683118170934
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
        0.37742717036587803,
        0.3692095417684053
      ],
      "min_gain": -5.5973277720167136e-05
    },
    {
      "epoch": 2,
      "weight": 0.5,
      "early_ndcg": [
        0.3771849128768766,
        0.36928289490477556
      ],
      "min_gain": -0.00029823076672158555
    },
    {
      "epoch": 2,
      "weight": 1.0,
      "early_ndcg": [
        0.3769022631258473,
        0.36919337444671835
      ],
      "min_gain": -0.0005808805177509035
    },
    {
      "epoch": 3,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 3,
      "weight": 0.25,
      "early_ndcg": [
        0.3773728213378853,
        0.3692376810579446
      ],
      "min_gain": -0.00011032230571289547
    },
    {
      "epoch": 3,
      "weight": 0.5,
      "early_ndcg": [
        0.3773078914457522,
        0.36926018877360806
      ],
      "min_gain": -0.00017525219784597645
    },
    {
      "epoch": 3,
      "weight": 1.0,
      "early_ndcg": [
        0.3771902988992795,
        0.3690953604061712
      ],
      "min_gain": -0.0002928447443186766
    },
    {
      "epoch": 4,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 4,
      "weight": 0.25,
      "early_ndcg": [
        0.377372704289267,
        0.3692187961879675
      ],
      "min_gain": -0.00011043935433119323
    },
    {
      "epoch": 4,
      "weight": 0.5,
      "early_ndcg": [
        0.3773103820733321,
        0.3693083177650699
      ],
      "min_gain": -0.00017276157026607786
    },
    {
      "epoch": 4,
      "weight": 1.0,
      "early_ndcg": [
        0.3774490791313738,
        0.369319762325768
      ],
      "min_gain": -3.4064512224374344e-05
    },
    {
      "epoch": 5,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 5,
      "weight": 0.25,
      "early_ndcg": [
        0.3773406500133474,
        0.3692274204980333
      ],
      "min_gain": -0.0001424936302508173
    },
    {
      "epoch": 5,
      "weight": 0.5,
      "early_ndcg": [
        0.3773008481806635,
        0.369199071544814
      ],
      "min_gain": -0.00018229546293468957
    },
    {
      "epoch": 5,
      "weight": 1.0,
      "early_ndcg": [
        0.3774030105358031,
        0.3693029895171507
      ],
      "min_gain": -8.013310779508842e-05
    },
    {
      "epoch": 6,
      "weight": 0.0,
      "early_ndcg": [
        0.3774831436435982,
        0.36923469299977935
      ],
      "min_gain": 0.0
    },
    {
      "epoch": 6,
      "weight": 0.25,
      "early_ndcg": [
        0.37734465752957985,
        0.36922916804447514
      ],
      "min_gain": -0.00013848611401834354
    },
    {
      "epoch": 6,
      "weight": 0.5,
      "early_ndcg": [
        0.3773844028442611,
        0.3692076639636291
      ],
      "min_gain": -9.874079933708257e-05
    },
    {
      "epoch": 6,
      "weight": 1.0,
      "early_ndcg": [
        0.37734795934079246,
        0.369177585723691
      ],
      "min_gain": -0.00013518430280573535
    }
  ],
  "split1_end": 1790073856,
  "holdout_feeds": 7133,
  "holdout_paired_bootstrap": {
    "delta": -0.00024673117714578,
    "ci95": [
      -0.0005248913324509563,
      -4.974451419999952e-06
    ],
    "user_clusters": 7126,
    "resamples": 2000
  },
  "holdout_by_positive_count": {
    "control": {
      "one": 0.3723576597616689,
      "multiple": 0.3918918207084175
    },
    "qsm-distillation-200k": {
      "one": 0.3720986571787576,
      "multiple": 0.3916810714923644
    }
  },
  "peak_cuda_mib": 144.8388671875,
  "distillation_coefficient": 0.02,
  "temperature": 1.0,
  "teacher": {
    "teacher_feeds": 200000,
    "student_feeds": 200000,
    "teacher_timestamps": [
      1789707648,
      1789772928
    ],
    "student_timestamps": [
      1789773056,
      1789851648
    ],
    "past_stats_feeds": 2708510,
    "trees": 800,
    "teacher_stats_cutoff": 1789707648,
    "seconds": 4284.857058900001
  }
}
```
