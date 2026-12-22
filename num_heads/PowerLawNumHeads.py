from ast import mod
from pyexpat import model
from turtle import mode

import pandas as pd
import csv
import numpy as np
from sklearn.svm import SVR
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

across=True
if across:
    with open('/Users/christopherlinder/Desktop/autoresearch/num_heads/results_muon_across.csv', 'r') as f:
        reader = csv.DictReader(f)
        model_ratios={}
        for row in reader:
            for k in row.keys():
                if k=='layers' or k=='num_params_M' or k=='loss' or k=='batch_size' or k=='model_scale' or k=='num_heads':
                    row[k] = float(row[k])
            if (row['layers'], row['model_scale']) not in model_ratios.keys():
                model_ratios[(row['layers'], row['model_scale'])]=[]
            model_ratios[(row['layers'], row['model_scale'])].append(row)

        print(model_ratios)
        num_heads_x=[]
        num_heads_y=[]
        for k in model_ratios.keys():
            model_ratios[k]=sorted(model_ratios[k], key=lambda x: x['loss'])
            curr=model_ratios[k][0]
            print(f"{k}: loss={model_ratios[k][0]['loss']}, tokens {curr['num_params_M']*1e6*curr['model_scale']}, scale {model_ratios[k][0]['model_scale']}, params={curr['num_params_M']*1e6}, num_heads={curr['num_heads']}")
            print('num_heads: ', curr['num_heads'])
            #(h, N, D)=(num_heads, params, tokens)
            num_heads_x.append(curr['num_params_M']*1e6) #last arg either Chinchilla ratio or actual tokens/param
            num_heads_y.append(curr['num_heads'])
        popt, _=curve_fit(
            lambda t, A, B, D: A*t**B + D,
            num_heads_x,
            num_heads_y,
            p0=[0,-.5,np.mean(num_heads_y[:-1])],
            maxfev=40000
        )
        print(num_heads_y)
        print(popt)
        i=0
        print(num_heads_y[i], popt[0]*num_heads_x[i]**popt[1] + popt[2])
        print(popt[0]*(20*1e9)**popt[1] + popt[2])

        ChinchillaRatios=[1,2,4]
        SL=lambda P: popt[0]*(P)**popt[1] + popt[2]
        params=np.arange(1e7,300e7,1e7)
        #for R, P in zip(ChinchillaRatios,params):
        plt.plot(params,SL(params))
        plt.title(r'Muon-num_heads power law $\alpha N^{-A}+\beta$')
        plt.xlabel("num_parameters (N)")
        plt.ylabel("num_heads")
        plt.legend()
        plt.show()