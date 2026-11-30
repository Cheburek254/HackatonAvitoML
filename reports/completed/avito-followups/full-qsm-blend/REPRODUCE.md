# full-qsm-blend

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2. Подтянуть объединённые прогнозы v3-qsm-full для full-qsm-blend. Для qsm-graph-200k сначала выполнить graph-history-200k в том же каталоге. Графовые профили и промежуточные прогнозы пересобираются из исходного датасета.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py full-qsm-blend --data C:/study/AvitoData/competition --output runs/avito-real/graph-followups-20261130 --gpu 0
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
      "model": "half-full-qsm",
      "val": {
        "ndcg": 0.3751762318575682,
        "ndcg_at_10": 0.2489126489623815,
        "ndcg_at_30": 0.3171504475125385
      },
      "tuning": {
        "ndcg": 0.37309251749424277,
        "ndcg_at_10": 0.2479259829328464,
        "ndcg_at_30": 0.31501410863090434
      },
      "holdout": {
        "ndcg": 0.3773058095539969,
        "ndcg_at_10": 0.2499210318805669,
        "ndcg_at_30": 0.31933380801264005
      },
      "holdout_by_history": {
        "empty": 0.4009703645945477,
        "short": 0.382060290412585,
        "long": 0.3766512978328239
      }
    }
  ],
  "train_feeds": 3151208,
  "component_replacement": 0.5,
  "early_splits": {
    "half-full-qsm": [
      0.37712497310563015,
      0.36907992619621827
    ],
    "fixed-control": [
      0.3774831436435982,
      0.36923469299977935
    ]
  },
  "holdout_paired_bootstrap": {
    "half-full-qsm": {
      "delta": -1.960111653739601e-05,
      "ci95": [
        -0.0006430586202512211,
        0.0006514863037670861
      ],
      "user_clusters": 7126,
      "resamples": 2000
    }
  }
}
```
