import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_results(bayesian_opt_results_csv_path):
    df = pd.read_csv(bayesian_opt_results_csv_path)

    mean_rTRE = df["mean_rTRE"].to_numpy()
    index = np.arange(len(mean_rTRE))
    best_tre = np.minimum.accumulate(mean_rTRE)

    plt.plot(index, best_tre)
    plt.xlabel("Iteration")
    plt.ylabel("Best rTRE")
    plt.savefig("results.png", bbox_inches="tight")

plot_results("results_LCC/bayesian_opt_results.csv")

