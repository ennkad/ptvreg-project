import pandas as pd 
import numpy 

df = pd.read_csv("results_LCC/bayesian_opt_results.csv")
hyperparams = df[df['mean_rTRE'] == df['mean_rTRE'].min()]
print(hyperparams)