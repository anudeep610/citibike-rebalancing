"""Phase 11: copy the headline table (from reports/tables/rl_e1_summary.csv, rl_forecast_value.csv) into README.md."""
import pandas as pd

from cbr.config import REPO_ROOT, load_config

cfg = load_config()
tab = cfg["paths"]["reports"] / "tables"
e1 = pd.read_csv(tab / "rl_e1_summary.csv").set_index(["policy", "source"])
ft = pd.read_csv(tab / "forecast_results_test.csv").query("subset == 'ops'").set_index("model")
rows = [("NoOp", ("noop", "none")), ("Random", ("random", "none")), ("Greedy, no forecast", ("greedy", "none")), ("Greedy, DNN forecasts", ("greedy", "best")),
        ("Tabular Q, DNN forecasts", ("tabular", "best")), ("REINFORCE, DNN forecasts", ("reinforce", "best")),
        ("DQN, no forecast", ("dqn", "none")), ("DQN, DNN forecasts", ("dqn", "best")), ("DQN, perfect forecasts", ("dqn", "perfect"))]
lines = ["| Policy | Trips saved per day | Sd over seeds | Served rate | Truck km per day |", "|---|---|---|---|---|"]
for name, key in rows:
    r = e1.loc[key]
    sd = "" if pd.isna(r["trips_saved_vs_noop_seed_sd"]) else f"{r['trips_saved_vs_noop_seed_sd']:.2f}"
    lines.append(f"| {name} | {r['trips_saved_vs_noop_mean']:.1f} | {sd} | {r['served_rate_mean']:.3f} | {r['truck_km_mean']:.1f} |")
lines += ["", f"Forecasting (test months, issue slots 06:00-24:00): seasonal naive MAE {ft.loc['seasonal_naive', 'MAE']:.2f}; "
          f"DNN MAE {ft.loc['dnn', 'MAE']:.2f} (skill {ft.loc['dnn', 'skill']:.3f}); GRU MAE {ft.loc['rnn_best', 'MAE']:.2f}; CNN-LSTM MAE {ft.loc['cnn_lstm', 'MAE']:.2f}.",
          "", "Numbers come from `reports/tables/`; the full set is in `reports/results_summary.md`. Evaluation uses an initial station fill of 0.3."]
p = REPO_ROOT / "README.md"
s = p.read_text()
a, b = s.index("<!-- HEADLINE:START -->") + len("<!-- HEADLINE:START -->"), s.index("<!-- HEADLINE:END -->")
p.write_text(s[:a] + "\n" + "\n".join(lines) + "\n" + s[b:])
print("README updated")
