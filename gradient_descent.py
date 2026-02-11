import numpy as np
import matplotlib.pyplot as plt

def z_function(x, y):
    return np.sin(5 * x) * np.cos(5 * y) / 5

def calculate_derivative(x, y):
   
    dz_dx = np.cos(5 * x) * np.cos(5 * y)
    dz_dy = -np.sin(5 * x) * np.sin(5 * y)
    return dz_dx, dz_dy


x = np.linspace(-1, 1, 50)
y = np.linspace(-1, 1, 50)
X, Y = np.meshgrid(x, y)
Z = z_function(X, Y)

current_pos = [0.7, 0.4] 
learning_rate = 0.01

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(projection='3d')

for i in range(200): 
    dz_dx, dz_dy = calculate_derivative(current_pos[0], current_pos[1])
    
    
    current_pos[0] -= learning_rate * dz_dx
    current_pos[1] -= learning_rate * dz_dy
    current_z = z_function(current_pos[0], current_pos[1])

   
    ax.clear()
    ax.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis', antialiased=True)
    ax.scatter(current_pos[0], current_pos[1], current_z, color='magenta', s=50, zorder=10)
    
    
    ax.set_title(f"Step {i} | Z: {current_z:.4f}")
    
    plt.pause(0.001)

plt.show()