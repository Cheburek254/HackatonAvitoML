# qsm-graph-200k

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2. Подтянуть объединённые прогнозы v3-qsm-full для full-qsm-blend. Для qsm-graph-200k сначала выполнить graph-history-200k в том же каталоге. Графовые профили и промежуточные прогнозы пересобираются из исходного датасета.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py qsm-graph-200k --data C:/study/AvitoData/competition --output runs/avito-real/graph-followups-20261130 --gpu 0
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
      "model": "half-qsm-graph",
      "val": {
        "ndcg": 0.37497334791549936,
        "ndcg_at_10": 0.24840984730340046,
        "ndcg_at_30": 0.31694086913836594
      },
      "tuning": {
        "ndcg": 0.37315138463033826,
        "ndcg_at_10": 0.24770325924808648,
        "ndcg_at_30": 0.3149118938528405
      },
      "holdout": {
        "ndcg": 0.3768354132945554,
        "ndcg_at_10": 0.24913198762631392,
        "ndcg_at_30": 0.31901450292941974
      },
      "holdout_by_history": {
        "empty": 0.39999271794886054,
        "short": 0.3824747637993271,
        "long": 0.37612976337601095
      }
    },
    {
      "model": "half-qsm-control",
      "val": {
        "ndcg": 0.37524897244105443,
        "ndcg_at_10": 0.24874297506076193,
        "ndcg_at_30": 0.31722354484254023
      },
      "tuning": {
        "ndcg": 0.37374792046708777,
        "ndcg_at_10": 0.24842122210877765,
        "ndcg_at_30": 0.31531497547125814
      },
      "holdout": {
        "ndcg": 0.37678306313083193,
        "ndcg_at_10": 0.2490718099156727,
        "ndcg_at_30": 0.31917412254011035
      },
      "holdout_by_history": {
        "empty": 0.39665908192107135,
        "short": 0.38467132671907883,
        "long": 0.3759761099788273
      }
    },
    {
      "model": "qsm-graph-standalone",
      "val": {
        "ndcg": 0.3693617407742727,
        "ndcg_at_10": 0.24100962232437453,
        "ndcg_at_30": 0.310537382153145
      },
      "tuning": {
        "ndcg": 0.36845739207954653,
        "ndcg_at_10": 0.24056325159344638,
        "ndcg_at_30": 0.3098903247647932
      },
      "holdout": {
        "ndcg": 0.3702859945222742,
        "ndcg_at_10": 0.2414658178421898,
        "ndcg_at_30": 0.3111986815168327
      },
      "holdout_by_history": {
        "empty": 0.3641132355824822,
        "short": 0.3740788184773003,
        "long": 0.3701243375781515
      }
    },
    {
      "model": "qsm-control-standalone",
      "val": {
        "ndcg": 0.36972002149190675,
        "ndcg_at_10": 0.24195932359017386,
        "ndcg_at_30": 0.31072861018521497
      },
      "tuning": {
        "ndcg": 0.3692461352414585,
        "ndcg_at_10": 0.24268574219799677,
        "ndcg_at_30": 0.31054520792747864
      },
      "holdout": {
        "ndcg": 0.3702043381561037,
        "ndcg_at_10": 0.24121691623689603,
        "ndcg_at_30": 0.310916049195307
      },
      "holdout_by_history": {
        "empty": 0.3695055898177943,
        "short": 0.3718667629693355,
        "long": 0.3701046053287157
      }
    }
  ],
  "train_feeds": 200000,
  "iterations": 800,
  "graph_columns": [
    "graph_user_cosine",
    "graph_history_cosine",
    "graph_log_neighbors",
    "graph_coherence"
  ],
  "earlier_stats_feeds": 2675059,
  "snapshot_cutoff": 1789689600,
  "holdout_reserve": {
    "qsm-control": {
      "feeds": 30000,
      "ndcg": 0.3817542584802832,
      "ndcg_at_10": 0.24873304559750356,
      "ndcg_at_30": 0.3211328116992045
    },
    "qsm-graph": {
      "feeds": 30000,
      "ndcg": 0.38212565329026166,
      "ndcg_at_10": 0.24879954156618853,
      "ndcg_at_30": 0.32159530243694906
    }
  },
  "reserved_timestamps": [
    1789843200,
    1789851648
  ],
  "seconds_by_model": {
    "qsm-control": 605.81,
    "qsm-graph": 2741.06
  },
  "component_replacement": 0.5,
  "early_splits": {
    "half-qsm-control": [
      0.378534009335614,
      0.3689854083910292
    ],
    "half-qsm-graph": [
      0.3773693507129432,
      0.3689541967057874
    ],
    "fixed-control": [
      0.3774831436435982,
      0.36923469299977935
    ]
  },
  "holdout_paired_bootstrap": {
    "half-qsm-control": {
      "delta": -0.0005423474122561096,
      "ci95": [
        -0.0018194200561557651,
        0.0007050536467982394
      ],
      "user_clusters": 7126,
      "resamples": 2000
    },
    "half-qsm-graph": {
      "delta": -0.0004899973235423779,
      "ci95": [
        -0.0016720568506793287,
        0.0007793425219967297
      ],
      "user_clusters": 7126,
      "resamples": 2000
    }
  }
}
```
