# joint-blend-weights-27

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py joint-blend-weights-27 --data C:/study/AvitoData/competition --output runs/avito-real/joint-blend-20261130 --gpu 0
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
      "model": "joint-blend-weights-27",
      "val": {
        "ndcg": 0.3753327217642248,
        "ndcg_at_10": 0.24914296139974856,
        "ndcg_at_30": 0.31716930998509857
      },
      "tuning": {
        "ndcg": 0.3734068175513566,
        "ndcg_at_10": 0.2484046153417139,
        "ndcg_at_30": 0.3150621032449412
      },
      "holdout": {
        "ndcg": 0.3773010158497132,
        "ndcg_at_10": 0.2498975587309113,
        "ndcg_at_30": 0.3193228971343857
      },
      "holdout_by_history": {
        "empty": 0.40275334441724536,
        "short": 0.38252825791877565,
        "long": 0.37658955738924466
      }
    }
  ],
  "trials": [
    {
      "dcn": 0.1,
      "robust": 0.1,
      "gru_delta": -0.05,
      "early_fit": 0.37672130512992225
    },
    {
      "dcn": 0.1,
      "robust": 0.1,
      "gru_delta": 0.0,
      "early_fit": 0.3767686501957633
    },
    {
      "dcn": 0.1,
      "robust": 0.1,
      "gru_delta": 0.05,
      "early_fit": 0.37710370086150735
    },
    {
      "dcn": 0.1,
      "robust": 0.15,
      "gru_delta": -0.05,
      "early_fit": 0.3762432618520765
    },
    {
      "dcn": 0.1,
      "robust": 0.15,
      "gru_delta": 0.0,
      "early_fit": 0.37682992297350243
    },
    {
      "dcn": 0.1,
      "robust": 0.15,
      "gru_delta": 0.05,
      "early_fit": 0.3771365642665981
    },
    {
      "dcn": 0.1,
      "robust": 0.2,
      "gru_delta": -0.05,
      "early_fit": 0.3764469000677618
    },
    {
      "dcn": 0.1,
      "robust": 0.2,
      "gru_delta": 0.0,
      "early_fit": 0.3769930701928965
    },
    {
      "dcn": 0.1,
      "robust": 0.2,
      "gru_delta": 0.05,
      "early_fit": 0.3771036945728296
    },
    {
      "dcn": 0.15,
      "robust": 0.1,
      "gru_delta": -0.05,
      "early_fit": 0.37709462626568885
    },
    {
      "dcn": 0.15,
      "robust": 0.1,
      "gru_delta": 0.0,
      "early_fit": 0.37655806209277765
    },
    {
      "dcn": 0.15,
      "robust": 0.1,
      "gru_delta": 0.05,
      "early_fit": 0.37710664587466486
    },
    {
      "dcn": 0.15,
      "robust": 0.15,
      "gru_delta": -0.05,
      "early_fit": 0.3768506733722034
    },
    {
      "dcn": 0.15,
      "robust": 0.15,
      "gru_delta": 0.0,
      "early_fit": 0.3774831436435982
    },
    {
      "dcn": 0.15,
      "robust": 0.15,
      "gru_delta": 0.05,
      "early_fit": 0.3769995443943834
    },
    {
      "dcn": 0.15,
      "robust": 0.2,
      "gru_delta": -0.05,
      "early_fit": 0.377339680505097
    },
    {
      "dcn": 0.15,
      "robust": 0.2,
      "gru_delta": 0.0,
      "early_fit": 0.37761822487276897
    },
    {
      "dcn": 0.15,
      "robust": 0.2,
      "gru_delta": 0.05,
      "early_fit": 0.37727524578390004
    },
    {
      "dcn": 0.2,
      "robust": 0.1,
      "gru_delta": -0.05,
      "early_fit": 0.37725005300534015
    },
    {
      "dcn": 0.2,
      "robust": 0.1,
      "gru_delta": 0.0,
      "early_fit": 0.3775257836323491
    },
    {
      "dcn": 0.2,
      "robust": 0.1,
      "gru_delta": 0.05,
      "early_fit": 0.3773721357518469
    },
    {
      "dcn": 0.2,
      "robust": 0.15,
      "gru_delta": -0.05,
      "early_fit": 0.37760595909046113
    },
    {
      "dcn": 0.2,
      "robust": 0.15,
      "gru_delta": 0.0,
      "early_fit": 0.37789395133531006
    },
    {
      "dcn": 0.2,
      "robust": 0.15,
      "gru_delta": 0.05,
      "early_fit": 0.37751950673353124
    },
    {
      "dcn": 0.2,
      "robust": 0.2,
      "gru_delta": -0.05,
      "early_fit": 0.3777911845576816
    },
    {
      "dcn": 0.2,
      "robust": 0.2,
      "gru_delta": 0.0,
      "early_fit": 0.3775743491220929
    },
    {
      "dcn": 0.2,
      "robust": 0.2,
      "gru_delta": 0.05,
      "early_fit": 0.37762585236760654
    }
  ],
  "selection": {
    "early_fit_feeds": 3636,
    "early_confirm_feeds": 3654,
    "cutoffs": [
      1790073856,
      1790107648
    ],
    "winner": {
      "dcn": 0.2,
      "robust": 0.15,
      "gru_delta": 0.0,
      "early_fit": 0.37789395133531006
    },
    "baseline_early_fit": 0.3774831436435982,
    "winner_early_confirm": 0.3689417878747192,
    "baseline_early_confirm": 0.36923469299977935,
    "confirmed": false
  },
  "holdout_feeds": 7133,
  "holdout_paired_bootstrap": {
    "delta": -2.4394851220234003e-05,
    "ci95": [
      -0.0006540979824652414,
      0.0006240579067297516
    ],
    "user_clusters": 7126,
    "resamples": 2000
  },
  "seconds": 7.98
}
```
