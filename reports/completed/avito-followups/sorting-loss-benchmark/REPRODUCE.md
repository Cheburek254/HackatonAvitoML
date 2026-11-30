# sorting-loss-benchmark

Нужны рабочая копия V4 b47fdcb, локальные артефакты V4, robust, двух частей XL и обычного DCN-V2.

```powershell
.\.venv\Scripts\python.exe planned_experiments.py sorting-loss-benchmark --data C:/study/AvitoData/competition --output runs/avito-real/qsm-followups-20261129 --gpu 0
```

```json
{
  "complete": true,
  "models": [],
  "benchmark": {
    "neural-ndcg-t1.0-s10": [
      {
        "width": 16,
        "lengths": [
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16
        ],
        "milliseconds": 9.179949993267655,
        "extra_cuda_mib": 0.48388671875,
        "approx_ndcg": 0.5506185293197632,
        "exact_ndcg": 0.6191240549087524,
        "valid": true
      },
      {
        "width": 66,
        "lengths": [
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          65
        ],
        "milliseconds": 8.021100016776472,
        "extra_cuda_mib": 7.53759765625,
        "approx_ndcg": 0.3371902108192444,
        "exact_ndcg": 0.3613613247871399,
        "valid": true
      },
      {
        "width": 299,
        "lengths": [
          298,
          298,
          298,
          298,
          297,
          297,
          297,
          296,
          296,
          295,
          295,
          295,
          294,
          294,
          294,
          294
        ],
        "milliseconds": 7.732400030363351,
        "extra_cuda_mib": 151.86474609375,
        "approx_ndcg": 0.2753276824951172,
        "exact_ndcg": 0.27284160256385803,
        "valid": true
      }
    ],
    "neural-ndcg-t1.0-s30": [
      {
        "width": 16,
        "lengths": [
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16
        ],
        "milliseconds": 24.42549998522736,
        "extra_cuda_mib": 1.2041015625,
        "approx_ndcg": 0.5499202609062195,
        "exact_ndcg": 0.6191240549087524,
        "valid": true
      },
      {
        "width": 66,
        "lengths": [
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          65
        ],
        "milliseconds": 21.539200039114803,
        "extra_cuda_mib": 18.5888671875,
        "approx_ndcg": 0.3378819227218628,
        "exact_ndcg": 0.3613613247871399,
        "valid": true
      },
      {
        "width": 299,
        "lengths": [
          298,
          298,
          298,
          298,
          297,
          297,
          297,
          296,
          296,
          295,
          295,
          295,
          294,
          294,
          294,
          294
        ],
        "milliseconds": 19.52900001197122,
        "extra_cuda_mib": 371.8115234375,
        "approx_ndcg": 0.2761058211326599,
        "exact_ndcg": 0.27284160256385803,
        "valid": true
      }
    ],
    "neural-ndcg-t0.25-s10": [
      {
        "width": 16,
        "lengths": [
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16
        ],
        "milliseconds": 8.699699974386021,
        "extra_cuda_mib": 0.4814453125,
        "approx_ndcg": 0.5813599824905396,
        "exact_ndcg": 0.6191240549087524,
        "valid": true
      },
      {
        "width": 66,
        "lengths": [
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          65
        ],
        "milliseconds": 8.389699971303344,
        "extra_cuda_mib": 7.5341796875,
        "approx_ndcg": 0.3466925621032715,
        "exact_ndcg": 0.3613613247871399,
        "valid": true
      },
      {
        "width": 299,
        "lengths": [
          298,
          298,
          298,
          298,
          297,
          297,
          297,
          296,
          296,
          295,
          295,
          295,
          294,
          294,
          294,
          294
        ],
        "milliseconds": 8.80369998048991,
        "extra_cuda_mib": 151.8505859375,
        "approx_ndcg": 0.2792256474494934,
        "exact_ndcg": 0.27284160256385803,
        "valid": true
      }
    ],
    "neural-ndcg-t0.25-s30": [
      {
        "width": 16,
        "lengths": [
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16
        ],
        "milliseconds": 21.761500014690682,
        "extra_cuda_mib": 1.2041015625,
        "approx_ndcg": 0.5827552676200867,
        "exact_ndcg": 0.6191240549087524,
        "valid": true
      },
      {
        "width": 66,
        "lengths": [
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          65
        ],
        "milliseconds": 20.712650002678856,
        "extra_cuda_mib": 18.5888671875,
        "approx_ndcg": 0.3477579355239868,
        "exact_ndcg": 0.3613613247871399,
        "valid": true
      },
      {
        "width": 299,
        "lengths": [
          298,
          298,
          298,
          298,
          297,
          297,
          297,
          296,
          296,
          295,
          295,
          295,
          294,
          294,
          294,
          294
        ],
        "milliseconds": 19.523900002241135,
        "extra_cuda_mib": 371.8115234375,
        "approx_ndcg": 0.2792165279388428,
        "exact_ndcg": 0.27284160256385803,
        "valid": true
      }
    ],
    "diffsort": [
      {
        "width": 16,
        "lengths": [
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16,
          16
        ],
        "milliseconds": 15.089599997736514,
        "extra_cuda_mib": 0.0810546875,
        "approx_ndcg": 0.5169521570205688,
        "exact_ndcg": 0.6191240549087524,
        "valid": true
      },
      {
        "width": 66,
        "lengths": [
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          66,
          65
        ],
        "milliseconds": 31.244449986843392,
        "extra_cuda_mib": 1.44482421875,
        "approx_ndcg": 0.287916898727417,
        "exact_ndcg": 0.3613613247871399,
        "valid": true
      },
      {
        "width": 299,
        "lengths": [
          298,
          298,
          298,
          298,
          297,
          297,
          297,
          296,
          296,
          295,
          295,
          295,
          294,
          294,
          294,
          294
        ],
        "milliseconds": 53.82115000975318,
        "extra_cuda_mib": 9.13037109375,
        "approx_ndcg": 0.22946321964263916,
        "exact_ndcg": 0.27284160256385803,
        "valid": true
      }
    ]
  },
  "selected_neural_ndcg": "neural-ndcg-t0.25-s30",
  "diffsort_accepted": false,
  "caps": {
    "ms": 50,
    "cuda_mib": 2048
  },
  "baseline": "neural-ndcg-t1.0-s10"
}
```
