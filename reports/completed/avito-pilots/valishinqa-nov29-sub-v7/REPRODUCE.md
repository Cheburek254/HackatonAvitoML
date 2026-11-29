# Сводка 29 ноября 2026 · `sub-v7` (**LB = `0.364509`**)

## 1. Сравнение 21-шардовых CatBoost (3.15M лент) в бленде с `3× gru-din-xl`
| Вариант | holdout NDCG | full val NDCG |
|---|---:|---:|
| **`rob21` (21/21 `din-events-v3-robust`, соло)** | **`0.372179`** | **`0.370962`** |
| `qsm21` (21/21 `din-events-v3-qsm`, соло) | `0.371294` | `0.369992` |
| **`45% rob21 + 55% 3× gru-din-xl` (`sub-v6`, `0.364057` LB)** | **`0.376789`** | **`0.375051`** |
| `45% qsm21 + 55% 3× gru-din-xl` | `0.374898` | `0.373064` |
| `25% qsm21 + 20% rob21 + 55% 3× gru-din-xl` | `0.376082` | `0.374107` |

Вывод: `v3-robust` (`recent` + `cold_drop=0.35`) на 3.15M лент оказался и сильнее соло (`+0.0010`), и на **`+0.0020`** сильнее в бленде с `3× gru-din-xl` за счёт большей разницы с нейронками.

## 2. Адаптация CatBoost к перемешанной выдаче `val` (`baseline=zscore(rob21)`)
Честная проверка (`ранняя val` `timestamp < 1790107648` → `поздняя val` / `holdout`):
- Базовый `rob21` (`sub-v6`): `holdout_solo = 0.372179` | `holdout_blend(45/55) = 0.376789`
- `FT lr=0.01, iters=60, depth=5`: `holdout_solo = 0.372941` | `holdout_blend = 0.376921`
- **`FT lr=0.01, iters=100, depth=5`:** `holdout_solo = 0.372413` | **`holdout_blend = 0.377052` (`+0.000263`)**
- `FT lr=0.02, iters=50, depth=5`: `holdout_solo = 0.372297` | `holdout_blend = 0.377049`

## 3. Итоговый сабмит `sub-v7` (**LB = `0.3645086634`**, **`+0.000452`** к `sub-v6`)
- Обучена дельта-модель `rob21_delta_model.cbm` (`QuerySoftMax`, `lr=0.01`, `100` деревьев, `depth=5`, `baseline=zscore(rob21)`) на полной `val` (`14 423` ленты).
- На `test` посчитано `rob21_ft = zscore(zscore(rob21) + delta(test))` со свежей `train+val` таблицей статистик.
- Финальный бленд: **`45% rob21_ft + 55% 3× gru-din-xl FT`** (`p1_ft + p2_ft + p3_ft`).
- Чекпоинт `rob21_delta_model.cbm` приложен к отчёту.
