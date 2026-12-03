# llm-decode-roofline

Fit a Roofline model to the decode step time of Qwen2.5-0.5B and test it on unseen batch sizes.

```
t(B, L) = t0 + max((W + B*L*c_kv) / BW, 2*P*B / F)
```

## Run

```
pip install -r requirements.txt
python3 -W ignore src/prompt_stats.py
python3 -W ignore src/bench.py
python3 -W ignore src/fit.py
cd report && pdflatex report.tex && pdflatex report.tex
```

| Step | Input | Output |
|------|-------|--------|
| `src/prompt_stats.py` | Alpaca JSON | `figs/prompt.png`, `report/generated/prompt.tex` |
| `src/bench.py` | random-weight Qwen2.5-0.5B | `results/results.csv`, `results/meta.json` |
| `src/fit.py` | `results/results.csv` | `figs/fit.png`, `results/metrics.json`, `report/generated/*.tex` |

## Notes

- Uses CUDA with fp16 if available, otherwise CPU with fp32. Included results are from a 2-thread CPU.
- Weights are random and the KV cache is synthetic. Step time does not depend on their values.
- Train on B in {1, 4, 16}, test on B in {2, 8}. Goal: median test error under 15%.
- Result on CPU: goal not met. See `report/report.pdf`.
