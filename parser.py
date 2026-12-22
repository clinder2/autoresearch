import numpy as np
import matplotlib.pyplot as plt
import torch


#ACROSS=DEFAULT
# a=torch.load('MUONDEFAULT_LOSS.pt')
# plt.plot(np.arange(a.shape[0]), a, color='red', label='ortho within')

# d=torch.load('MUONWITHIN_LOSS.pt')
# plt.plot(np.arange(d.shape[0]), d, color='orange', label='muon within head')

d=torch.load('muonstandard_LOSS.pt')
plt.plot(np.arange(d.shape[0]), d, color='green', label='muon default')

c=torch.load('/Users/christopherlinder/Desktop/autoresearch/stiefelSGD_LOSSQK (1).pt')
plt.plot(np.arange(c.shape[0]), c, color='blue', label='S_SGD')

# b=torch.load('/Users/christopherlinder/Desktop/autoresearch/STIEFELADAM_LOSS.pt')
# plt.plot(np.arange(b.shape[0]), b, color='yellow', label='S_Adam')

b=torch.load('/Users/christopherlinder/Desktop/autoresearch/SGD_LOSS_QK.pt')
plt.plot(np.arange(b.shape[0]), b, color='red', label='SGD')

# c=torch.load('/Users/christopherlinder/Desktop/autoresearch/nanochat_default.pt')
# plt.plot(np.arange(c.shape[0]), c, label='Default')
plt.xlabel("iterations")
plt.ylabel("loss")
plt.legend()
plt.show()