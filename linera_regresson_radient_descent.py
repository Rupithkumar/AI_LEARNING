import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['figure.figsize'] = (10.0, 7.0)


data = pd.read_csv('data.csv')
X = data.iloc[:, 0]
Y = data.iloc[:, 1]


m = 0
c = 0
L = 0.0001  
epochs = 1000
n = float(len(X))


for i in range(epochs): 
    Y_pred = m * X + c  
    
    
    D_m = (-2/n) * sum(X * (Y - Y_pred))
    D_c = (-2/n) * sum(Y - Y_pred)
    
    
    m = m - L * D_m
    c = c - L * D_c
    
    
    if i % 100 == 0:
        loss = np.mean((Y - Y_pred)**2)
        print(f"Epoch {i}: Loss {loss:.4f}")


Y_final_pred = m * X + c

plt.scatter(X, Y, label='Actual Data')
plt.plot([min(X), max(X)], [min(Y_final_pred), max(Y_final_pred)], color='red', label='Regression Line') 
plt.legend()
plt.show()