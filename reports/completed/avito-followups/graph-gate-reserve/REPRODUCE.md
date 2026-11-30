# graph-gate-reserve

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2. Подтянуть объединённые прогнозы v3-qsm-full для full-qsm-blend. Для qsm-graph-200k сначала выполнить graph-history-200k в том же каталоге. Для graph-gate-reserve нужны результаты graph-history-200k и qsm-graph-200k из того же каталога. Графовые профили и промежуточные прогнозы пересобираются из исходного датасета.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py graph-gate-reserve --data C:/study/AvitoData/competition --output runs/avito-real/graph-followups-20261130 --gpu 0
```

```json
{
  "complete": true,
  "val_feeds": 14423,
  "tuning_cutoff_timestamp": 1790107648,
  "models": [
    {
      "model": "graph-fixed",
      "val": {
        "ndcg": 0.37525512026413854,
        "ndcg_at_10": 0.24948522950753882,
        "ndcg_at_30": 0.3172400038921374
      },
      "tuning": {
        "ndcg": 0.372902495987342,
        "ndcg_at_10": 0.24823975744088117,
        "ndcg_at_30": 0.31456738489178315
      },
      "holdout": {
        "ndcg": 0.37765952668188946,
        "ndcg_at_10": 0.25075811488059935,
        "ndcg_at_30": 0.31997144823710805
      },
      "holdout_by_history": {
        "empty": 0.40302502615654723,
        "short": 0.38261606645279655,
        "long": 0.37696719499600745
      }
    },
    {
      "model": "graph-five-plus",
      "val": {
        "ndcg": 0.37523077966278223,
        "ndcg_at_10": 0.2494396803919678,
        "ndcg_at_30": 0.3172156632907811
      },
      "tuning": {
        "ndcg": 0.3729912025169747,
        "ndcg_at_10": 0.24828796515621138,
        "ndcg_at_30": 0.31465609142141593
      },
      "holdout": {
        "ndcg": 0.37751965073987537,
        "ndcg_at_10": 0.2506167453111843,
        "ndcg_at_30": 0.31983157229509396
      },
      "holdout_by_history": {
        "empty": 0.40326488754580764,
        "short": 0.38231576885286206,
        "long": 0.37683244913523883
      }
    },
    {
      "model": "control",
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
  "graph_history_feeds": 1000000,
  "graph_weight": 0.025,
  "minimum_supported_candidates": 5,
  "single_neighbor_multiplier": 0.5,
  "val_gated_feeds": 12232,
  "early_ndcg": {
    "control": [
      0.3774831436435982,
      0.36923469299977935
    ],
    "graph-fixed": [
      0.37708366752365047,
      0.3687419213551635
    ],
    "graph-five-plus": [
      0.37711689979656143,
      0.3688858288693171
    ]
  },
  "holdout_paired_bootstrap": {
    "graph-fixed": {
      "delta": 0.0003341160015840609,
      "ci95": [
        -0.00023952978300879644,
        0.0008955286577347876
      ],
      "user_clusters": 7126,
      "resamples": 2000
    },
    "graph-five-plus": {
      "delta": 0.00019424005279563745,
      "ci95": [
        -0.0003462197247872831,
        0.0007343484945772299
      ],
      "user_clusters": 7126,
      "resamples": 2000
    }
  },
  "reserve_qsm_proxy": {
    "control": {
      "ndcg": 0.3817542584802832,
      "ndcg_at_10": 0.24873304559750356,
      "ndcg_at_30": 0.3211328116992045
    },
    "graph-fixed": {
      "ndcg": 0.3817766022562317,
      "ndcg_at_10": 0.24870148799193595,
      "ndcg_at_30": 0.321170878312706
    },
    "graph-five-plus": {
      "ndcg": 0.3817479601380763,
      "ndcg_at_10": 0.24865436349293896,
      "ndcg_at_30": 0.32114223619455057
    }
  },
  "reserve_paired_bootstrap": {
    "graph-fixed": {
      "delta": 2.2343687216440837e-05,
      "ci95": [
        -0.00019150711278504378,
        0.0002372171482024783
      ],
      "user_clusters": 29773,
      "resamples": 2000
    },
    "graph-five-plus": {
      "delta": -6.29842480023702e-06,
      "ci95": [
        -0.0002003773064940872,
        0.00018820403655225496
      ],
      "user_clusters": 29773,
      "resamples": 2000
    }
  },
  "reserve_feeds": 30000,
  "reserve_gated_feeds": 25935,
  "reserve_timestamps": [
    1789843200,
    1789851648
  ]
}
```
