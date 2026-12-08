"""Train the forecaster and run the federated-learning experiments for the report.
Usage:  python train.py            (forecaster + FL comparison)
        python train.py --quick    (forecaster only)
"""
import json
import os
import sys

from stresssense import federated, forecaster

if __name__ == "__main__":
    print("== Training deadline-aware forecaster ==")
    _, metrics = forecaster.train()

    if "--quick" not in sys.argv:
        print("\n== Federated learning experiments (50 clients, 30 rounds) ==")
        results = {"FedAvg (no DP)": federated.run_simulation(dp=False)[-1]["mae"]}
        for nm in (0.3, 0.5, 1.0):
            mae = federated.run_simulation(dp=True, clip=1.0, noise_mult=nm)[-1]["mae"]
            results[f"FedAvg + DP (noise={nm}, eps~{federated.epsilon_estimate(nm, 30):.0f})"] = mae
        results["Centralised GBM (no privacy)"] = metrics["model"]["mae"]
        for k, v in results.items():
            print(f"  {k:45s} MAE = {v:.2f}")
        with open(os.path.join(forecaster.MODEL_DIR, "federated_results.json"), "w") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved model + metrics to {forecaster.MODEL_DIR}")
