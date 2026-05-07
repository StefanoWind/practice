import numpy as np
import shap
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt
from itertools import combinations
import math
plt.close('all')

#%% Inputs
N = 1000
noise_std=0.0001
coeffs=[1,-2,0.1]
retrain=False

#%% Initialization
M=len(coeffs)
rng = np.random.default_rng(seed=0)
X = rng.standard_normal((N, M))
y=X@np.array(coeffs)+rng.standard_normal(N)*noise_std

#%% Main

#fit
model = LinearRegression().fit(X, y)
print(model.coef_)

#shap
explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
shap_values = explainer.shap_values(X)


#shap check
phi=np.zeros_like(X)
X_mean=np.outer(np.mean(X,axis=0),np.ones(N)).T
for i in range(M):
    S_i=np.arange(M)
    S_i=S_i[S_i!=i]
    s=0
    for size in range(len(S_i) + 1):
        for Q in combinations(S_i, size):
           
            X_Q=X_mean.copy()
            X_Q[:,Q]=X[:,Q]
            
            X_Q_i=X_Q.copy()
            X_Q_i[:,i]=X[:,i]
            
            if retrain:
                model_Q = LinearRegression().fit(X_Q, y)
                model_Q_i = LinearRegression().fit(X_Q_i, y)
            else:
                model_Q=model_Q_i=model
                
            Delta_Q=model_Q.predict(X_Q)
            Delta_Q_i=model_Q_i.predict(X_Q_i)
            weight=math.factorial(len(Q))*(math.factorial(M-len(Q)-1))/math.factorial(M)
            
            s+=weight*(Delta_Q_i-Delta_Q)
            
    phi[:,i]=s

#%% Plots
features = [f'X{i}' for i in range(M)]
x = np.arange(M)
width = 0.25

shap_importance = np.abs(shap_values).mean(axis=0)

fig, ax = plt.subplots()
ax.bar(x - width, coeffs, width, label='True coeffs')
ax.bar(x, model.coef_, width, label='Model coeffs')
ax.bar(x + width, shap_importance, width, label='SHAP importance')
ax.set_xticks(x, features)
ax.legend()
plt.tight_layout()
plt.show()
plt.grid()

x_lim = [X.min(), X.max()]
shap_lim = [shap_values.min(), shap_values.max()]
x_line = np.array(x_lim)

fig, axes = plt.subplots(1, M, figsize=(4 * M, 4), sharey=True)
for i, ax in enumerate(axes):
    ax.scatter(X[:, i], shap_values[:, i], s=5, alpha=0.4)
    ax.scatter(X[:, i], phi[:, i], s=5, alpha=0.4)
    ax.plot(x_line, model.coef_[i] * x_line, color='k',label=f'm={model.coef_[i]:.2f}')
    ax.set_xlim(x_lim)
    ax.set_ylim(shap_lim)
    ax.set_xlabel(features[i])
    ax.set_ylabel('SHAP value' if i == 0 else '')
    ax.grid(True)
    ax.legend()
plt.tight_layout()
plt.show()
