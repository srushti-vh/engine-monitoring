# Engine Condition Monitoring

Early warning of equipment failures from sensor time series. The model tries to warn 48 hours before an engine fails.

**The data is simulated.** No real engine data is used. `simulate.py` makes 120 engines with a daily load cycle and three sensors (temperature, filter pressure drop, vibration). About half of them slowly degrade over their last 5 days and then fail. All engines also get short harmless surges, which makes the problem harder. The numbers below only describe this simulation.

## Files

- `simulate.py` makes the data.
- `features.py` builds rolling features (mean, spread, trend) over 12 and 48 hours. There is a naive version (O(n * w)) and a faster running-sum version (O(n)).
- `bench.py` times the two versions and checks they give the same result. The fast one was about 240x to 340x quicker in my run.
- `train.py` compares a fixed limit, logistic regression and a random forest.
- `test_project.py` has the tests.

## How to run

```
pip install -r requirements.txt
python simulate.py
python bench.py
python train.py
pytest -q
```

## Method

- Features only use past hours, so nothing from the future leaks in.
- Engines are split into train, validation and test sets, so the test engines are completely unseen.
- The alarm threshold is picked on the validation engines and then used unchanged on the test engines.

## Results (one run, seed 7, 24 test engines, 10 of them fail)

| Method | ROC-AUC | F1 | Failures caught | Average warning (hours) | False alarm hours per 30 days |
|---|---|---|---|---|---|
| Fixed limit | 0.68 | 0.09 | 8 of 10 | 40.5 | 61.7 |
| Logistic regression | 0.94 | 0.50 | 10 of 10 | 34.0 | 3.5 |
| Random forest | 0.89 | 0.38 | 10 of 10 | 30.6 | 15.5 |

Results change a little with the seed and the split. Only 10 test engines fail, so this is not strong evidence.

## Limits and next steps

- Simulated data has none of the missing readings, sensor drift or maintenance events of real data.
- Next steps: try a real public dataset such as NASA's turbofan engine data, add ARIMA or exponential smoothing as another baseline, and predict time to failure instead of yes or no.
