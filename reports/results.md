## macro-F1 (среднее ± std по сидам)

| модель | val | phone test | drop (val − test) |
|---|---|---|---|
| scratch | 0.642 ± 0.008 | 0.556 ± 0.016 | 0.086 |
| resnet18 | 0.969 ± 0.003 | 0.947 ± 0.005 | 0.022 |

## Доверительные интервалы (95%, bootstrap, 2000 итераций)

- domain drop scratch: 0.086  CI [0.010, 0.161]
- domain drop resnet18: 0.022  CI [-0.009, 0.056]
- ГЛАВНОЕ СРАВНЕНИЕ resnet18 − scratch на телефонном тесте: Δ macro-F1 = 0.391  CI [0.328, 0.457]

## Калибровка (ECE, среднее по сидам) и selective prediction

| модель | ECE val до | ECE val после | ECE test до | ECE test после | T | порог | покрытие test | точность test (оставшиеся) |
|---|---|---|---|---|---|---|---|---|
| scratch | 0.078 | 0.072 | 0.114 | 0.135 | 0.924 | 0.000 | 1.000 | 0.558 |
| resnet18 | 0.015 | 0.016 | 0.037 | 0.035 | 0.907 | 0.434 | 0.978 | 0.956 |

Галерея: 15 ошибок (сначала resnet18 по всем сидам, при нехватке добавляется scratch).

Ошибок на тесте (resnet18, seed 17): 10 из 200. Заполните колонку cause в reports/failure_cases.csv (light / angle / background / look-alike / label error).

```
              precision    recall  f1-score   support

        book      0.870     1.000     0.930        40
      bottle      0.973     0.900     0.935        40
         cup      0.974     0.950     0.962        40
      laptop      0.951     0.975     0.963        40
      remote      1.000     0.925     0.961        40

    accuracy                          0.950       200
   macro avg      0.954     0.950     0.950       200
weighted avg      0.954     0.950     0.950       200
```