import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay
from itertools import combinations
import math
plt.close('all')

#%% Inputs
retrain=False
N = 1000
seed = 42
phi = 0.9
x2_avg = 3
x2_std = 10
x3_std = 3.0
rho = 0.9
w2_x5 = 0.5
w3_x5 = -0.7
omega_x4 = 1.0
y_std = 3.0
noise_std = 1
fig_size = (18, 4)
n_estimators = 10
max_features = "sqrt"
test_size = 0.2
amp_a = 1
amp_b = 5
amp_blog = 1
amp_c = 1
amp_d = 1
clustering_cutoff = 1

#%% Initialization 
rng = np.random.default_rng(seed)

#%% Main

#normal standard variable
x1 = rng.standard_normal(N)

#standard variable
x2 = x2_avg + x2_std * rng.standard_normal(N)

#AR(1) process
sigma_e = x3_std * np.sqrt(1 - phi**2)
x3 = np.empty(N)
x3[0] = rng.normal(0, x3_std)
for t in range(1, N):
    x3[t] = phi * x3[t - 1] + sigma_e * rng.standard_normal()

#single-correlated process
x4 = rho * (x1 - x1.mean()) / x1.std() + np.sqrt(1 - rho**2) * rng.standard_normal(N)

#double-correlated process
z2 = (x2 - x2.mean()) / x2.std()
z3 = (x3 - x3.mean()) / x3.std()
x5_std = x1*x2
x5 = (x5_std - x5_std.mean()) / x5_std.std()

#build target
terms = {
    "x1": x1,
    "x2**2": x2**2,
    "log(|x3|+eps)": np.log(np.abs(x3) + 1e-6),
    "cos(omega_x4*x4)": np.cos(omega_x4 * x4),
    "x5": x5,
}
coeffs = {name: y_std / t.std() for name, t in terms.items()}
a, b, c, d = coeffs["x1"], coeffs["x2**2"], coeffs["cos(omega_x4*x4)"], coeffs["x5"]
b_log = coeffs["log(|x3|+eps)"]

print(f"a={a:.4f}, b={b:.4f}, b_log={b_log:.4f}, c={c:.4f}, d={d:.4f}")

noise = rng.normal(0, noise_std, N)
y = (+ amp_a * a * x1
     + amp_b * b * x2**2
     + amp_blog * b_log * np.log(np.abs(x3) + 1e-6)
     + amp_c * c * np.cos(d * x4)
     + amp_d * d * x5
     + noise)

# Random forest
X = np.column_stack([x1, x2, x3, x4, x5])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
rf = RandomForestRegressor(n_estimators=n_estimators, max_features=max_features, random_state=seed)
rf.fit(X_train, y_train)
print(f"Train R²={rf.score(X_train, y_train):.4f}, Test R²={rf.score(X_test, y_test):.4f}")
importances = rf.feature_importances_

# SHAP
explainer = shap.TreeExplainer(rf, X, feature_perturbation='interventional')
shap_values = explainer.shap_values(X)
clustering = shap.utils.hclust(X, y)

# SHAP check
phi=np.zeros_like(X)
M=len(X[0,:])
X_mean=np.outer(np.mean(X,axis=0),np.ones(N)).T
for i in range(M):
    S_i=np.arange(M)
    S_i=S_i[S_i!=i]
    s=0
    for size in range(len(S_i) + 1):
        for Q in combinations(S_i, size):
            
            Delta_Q=np.zeros((N,N))
            Delta_Q_i=np.zeros((N,N))
            for j in range(N):
                X_Q=np.outer((X[j,:]),np.ones(N)).T
                X_Q[:,Q]=X[:,Q]
                
                X_Q_i=X_Q.copy()
                X_Q_i[:,i]=X[:,i]
                
                Delta_Q[:,j]=rf.predict(X_Q)
                Delta_Q_i[:,j]=rf.predict(X_Q_i)
            weight=math.factorial(len(Q))*(math.factorial(M-len(Q)-1))/math.factorial(M)
            
            s+=weight*(np.mean(Delta_Q_i,axis=1)-np.mean(Delta_Q,axis=1))
    
    print(f'Phi{i} done')
    phi[:,i]=s
    
#%% Plots
features = [x1, x2, x3, x4, x5]
labels = ["x1", "x2", "x3", "x4", "x5"]

fig, ax = plt.subplots()
ax.bar(labels, importances)
ax.axhline(1 / 5, linestyle="--", color="k")
ax.set_xlabel("Feature")
ax.set_ylabel("Importance")
ax.set_title("RF feature importances")
plt.tight_layout()
plt.show()

fig=plt.figure()
shap.summary_plot(shap_values, X, feature_names=labels, plot_type="violin", show=False)
plt.tight_layout()
plt.show()

fig=plt.figure()
shap_exp = shap.Explanation(values=shap_values, data=X, feature_names=labels)
shap.plots.bar(shap_exp, clustering=clustering, clustering_cutoff=clustering_cutoff, show=False)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 5, figsize=fig_size)

for ax, xi, lbl in zip(axes, features, labels):
    ax.scatter(xi, y, s=5, alpha=0.3)
    ax.grid(True)
    ax.set_xlabel(lbl)
    ax.set_ylabel("y")
    ax.set_title(f"y vs {lbl}")
    
PartialDependenceDisplay.from_estimator(rf, X, features=list(range(5)), feature_names=labels, ax=axes)
    
plt.suptitle("Partial dependence plots")
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, M, figsize=(4 * M, 4), sharey=True)
for i, ax in enumerate(axes):
    ax.plot([shap_values[:,i].min(),shap_values[:,i].max()],
             [shap_values[:,i].min(),shap_values[:,i].max()],
             '-k')
    ax.scatter(shap_values[:, i],phi[:, i], s=5, alpha=0.4)
    ax.set_xlabel(r'SHAP for $x_{'+str(i)+'}$')
    ax.set_ylabel(r'SHAP check for $x_{'+str(i)+'}$')
    ax.grid(True)
plt.tight_layout()
plt.show()