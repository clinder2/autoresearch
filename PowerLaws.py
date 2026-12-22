import csv
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

Adam=False
if Adam:
    with open('results_updated_final.csv', 'r') as f:
        reader = csv.DictReader(f)
        model_ratios={}
        for row in reader:
            for k in row.keys():
                if k!='stiefel_type' and k!='stiefel_momentum':
                    row[k] = float(row[k])
            if (row['layers'], row['model_scale']) not in model_ratios.keys():
                model_ratios[(row['layers'], row['model_scale'])]=[]
            model_ratios[(row['layers'], row['model_scale'])].append(row)

        batch_size_x=[]
        batch_size_y=[]
        for k in model_ratios.keys():
            model_ratios[k]=sorted(model_ratios[k], key=lambda x: x['loss'])
            curr=model_ratios[k][0]
            print(f"{k}: loss={model_ratios[k][0]['loss']}, tokens {curr['num_params_M']*1e6*curr['model_scale']}, scale {model_ratios[k][0]['model_scale']}, params={curr['num_params_M']*1e6}")
            print('batch_size: ', curr['batch_size'], 'lr: ', curr['stiefel_lr'])
            #(h, N, D)=(batch_size, params, tokens)
            batch_size_x.append((curr['num_params_M']*1e6, k[1]/20.0)) #last arg either Chinchilla ratio or actual tokens/param
            batch_size_y.append(curr['batch_size'])
        popt, _=curve_fit(
            lambda t, A, B, C, D: A*t[:,0]**B * t[:,1]**C + D,
            batch_size_x[2:],
            batch_size_y[2:],
            p0=[0,-.5,-.5,np.mean(batch_size_y[:-1])],
            maxfev=40000
        )
        print(batch_size_y)
        print(popt)
        i=0
        print(batch_size_y[i], popt[0]*batch_size_x[i][0]**popt[1] * batch_size_x[i][1]**popt[2] + popt[3])
        print(popt[0]*(20*1e9)**popt[1] * 4**popt[2] + popt[3])

        ChinchillaRatios=[1,2,4]
        SL=lambda P, ratio: popt[0]*(P)**popt[1] * ratio**popt[2] + popt[3]
        params=np.arange(1e7,30e7,1e7)
        for R in ChinchillaRatios:
            plt.plot(params,SL(params,R),label=f'D={R}')
        plt.title(r'StiefelAdam-batch_size power law $\alpha N^{-A}D^{-B}+\beta,~D=4$')
        plt.xlabel("num_parameters (N)")
        plt.ylabel("batch_size (tokens)")
        plt.legend()
        plt.show()

        # for i in range(5):
        #     temp=data[16*i:i*16+16]
        #     a=np.argmin(temp)
        #     print(f"Run {i+1}: Min loss = {temp[a]} at step {a}")
        # data=data[:16]

        # rbf=SVR(kernel='rbf', C=1e3, gamma=0.1)
        # plt.plot(np.arange(len(data)), data, 'o', color='black', label='data')
        # plt.show()

else:
    with open('data/tsv/results_StiefelSGD.csv', 'r') as f:
        print("SGD")
        reader = csv.DictReader(f)
        model_ratios={}
        for row in reader:
            for k in row.keys():
                if k!='stiefel_type' and k!='stiefel_beta1' and k!='stiefel_beta2':
                    row[k] = float(row[k])
            if (row['layers'], row['model_scale']) not in model_ratios.keys():
                model_ratios[(row['layers'], row['model_scale'])]=[]
            model_ratios[(row['layers'], row['model_scale'])].append(row)
        batch_size_x=[]
        batch_size_y=[]
        for k in model_ratios.keys():
            model_ratios[k]=sorted(model_ratios[k], key=lambda x: x['loss'])
            curr=model_ratios[k][0]
            print(f"{k}: loss={model_ratios[k][0]['loss']}, tokens {curr['num_params_M']*1e6*curr['model_scale']}, scale {model_ratios[k][0]['model_scale']}, params={curr['num_params_M']*1e6}")
            print(curr['batch_size'], curr['stiefel_lr'], curr['stiefel_momentum'])
            #(h, N, D)=(batch_size, params, tokens)
            batch_size_x.append((curr['num_params_M']*1e6, k[1]/20.0))
            batch_size_y.append(curr['batch_size'])
        popt, _=curve_fit(
            lambda t, A, B, C, D: A*t[:,0]**B * t[:,1]**C + D,
            batch_size_x,
            batch_size_y,
            p0=[0,-.5,-.5,np.mean(batch_size_y[:-1])],
            maxfev=40000
        )
        print(batch_size_y)
        print(popt)
        i=0
        print(batch_size_y[i], popt[0]*batch_size_x[i][0]**popt[1] * batch_size_x[i][1]**popt[2] + popt[3])
        print(popt[0]*(200*1e6)**popt[1] * 4**popt[2] + popt[3])

        # ChinchillaRatios=[4]
        # SL=lambda P, ratio: popt[0]*(P)**popt[1] * ratio**popt[2] + popt[3]
        # params=np.arange(1e7,400e7,1e7)
        # for R in ChinchillaRatios:
        #     plt.plot(params,SL(params,R))
        # plt.show()

        ChinchillaRatios=[1,2,4]
        SL=lambda P, ratio: popt[0]*(P)**popt[1] * ratio**popt[2] + popt[3]
        params=np.arange(1e7,80e7,1e7)
        for R in ChinchillaRatios:
            plt.plot(params,SL(params,R),label=f'D={R}')
        plt.title(r'StiefelSGD-batch_size power law $\alpha N^{-A}D^{-B}+\beta,~D=4$')
        plt.xlabel("num_parameters (N)")
        plt.ylabel("batch_size (tokens)")
        plt.legend()
        plt.show()

#lr=.001, batch_size=32768=2**15