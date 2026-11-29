import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

np.random.seed(42)

# Filtrado de datos
df = pd.read_csv('pokemon.csv') 
features = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
df_clean = df.dropna(subset=features + ['type1', 'name']).reset_index(drop=True)

data = df_clean[features].values
nombres = df_clean['name'].values
tipos = df_clean['type1'].values

data_norm = (data - np.mean(data, axis=0)) / np.std(data, axis=0)

# Entrenamiento
grid_x, grid_y = 10, 10
input_len = data_norm.shape[1]
epochs = 1000
learning_rate_0 = 0.5
sigma_0 = 1

weights = np.random.rand(grid_x, grid_y, input_len)
X, Y = np.meshgrid(np.arange(grid_x), np.arange(grid_y), indexing='ij')
pos = np.dstack((X, Y))

for epoch in range(epochs):
    lr = learning_rate_0 * np.exp(-epoch / epochs)
    sigma = sigma_0 * np.exp(-epoch / epochs)
    idx = np.random.randint(0, len(data_norm))
    x = data_norm[idx]
    
    dists = np.linalg.norm(weights - x, axis=2)
    bmu_idx = np.unravel_index(np.argmin(dists, axis=None), dists.shape)
    
    dists_bmu = np.sum((pos - np.array(bmu_idx))**2, axis=2)
    h = np.exp(-dists_bmu / (2 * sigma**2))[..., np.newaxis]
    weights += lr * h * (x - weights)

# Recogemos los resultados
bmu_dict = defaultdict(list)
hit_map = np.zeros((grid_x, grid_y))
for i, x in enumerate(data_norm):
    dists = np.linalg.norm(weights - x, axis=2)
    bmu = np.unravel_index(np.argmin(dists, axis=None), dists.shape)
    hit_map[bmu] += 1
    bmu_dict[bmu].append({'name': nombres[i], 'type': tipos[i]})

# Visualización y análisis
# Mapa de distancias (U-matrix)
u_matrix = np.zeros((grid_x, grid_y))
for i in range(grid_x):
    for j in range(grid_y):
        neighbors = []
        if i > 0: neighbors.append(weights[i-1, j])
        if i < grid_x-1: neighbors.append(weights[i+1, j])
        if j > 0: neighbors.append(weights[i, j-1])
        if j < grid_y-1: neighbors.append(weights[i, j+1])
        dists_vecinos = [np.linalg.norm(weights[i, j] - n) for n in neighbors]
        u_matrix[i, j] = np.mean(dists_vecinos)

plt.figure(figsize=(10, 8))
plt.pcolor(u_matrix.T, cmap='bone_r')
plt.colorbar(label='Distancia')
plt.title("Mapa de Distancias (U-Matrix)")
plt.show()

# Mapa de frecuencias de activación (hit map).
plt.figure(figsize=(10, 8))
plt.pcolor(hit_map.T, cmap='Blues')
plt.colorbar(label='Frecuencias')
for i in range(grid_x):
    for j in range(grid_y):
        if hit_map[i, j] > 0:
            plt.text(i + 0.5, j + 0.5, str(int(hit_map[i,j])), color='black', ha='center', va='center', fontsize=8)
plt.title("Mapa de frecuencias de activación (hit map).")
plt.show()

# Mapas de componentes para cada variable.

plt.figure(figsize=(16, 12))
for idx, feature in enumerate(features):
    plt.subplot(2, 3, idx + 1)
    peso_matriz = weights[:, :, idx]
    plt.pcolor(peso_matriz.T, cmap='viridis')
    plt.colorbar()
    plt.title(f"{feature.upper()}")

plt.suptitle("Mapas de Componentes por cada Variable", fontsize=16)
plt.tight_layout()
plt.show()

# Etiquetado de las neuronas con los tipos de Pokémon dominantes.
plt.figure(figsize=(10, 10))
plt.pcolor(u_matrix.T, cmap='bone_r', alpha=0.2) 
for i in range(grid_x):
    for j in range(grid_y):
        if bmu_dict[(i, j)]:
            tipos_celda = [p['type'] for p in bmu_dict[(i, j)]]
            tipo_dom = Counter(tipos_celda).most_common(1)[0][0]
            plt.text(i + 0.5, j + 0.5, tipo_dom,
                     color='black', ha='center', va='center', fontsize=8,
                     bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='round,pad=0.2'))
plt.title("Etiquetado de las neuronas con los tipos de Pokémon dominantes.")
plt.xlim(0, grid_x)
plt.ylim(0, grid_y)
plt.show()