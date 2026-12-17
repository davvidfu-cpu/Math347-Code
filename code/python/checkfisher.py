import numpy as np

rng = np.random.default_rng(0)
N, K = 6, 2
W = rng.normal(size=(K, N)) * 0.7
Q = W @ W.T


def slope(x):
    return np.sqrt(2 / np.pi) * np.exp(-x**2 / 2)


S = 2000000
X = rng.normal(size=(S, N))
H = X @ W.T
guess = np.zeros((K * N, K * N))
for i in range(K):
    for j in range(K):
        w = slope(H[:, i]) * slope(H[:, j])
        guess[i*N:(i+1)*N, j*N:(j+1)*N] = (X * w[:, None]).T @ X / S

exact = np.zeros((K * N, K * N))
for i in range(K):
    for j in range(K):
        D = (1 + Q[i, i]) * (1 + Q[j, j]) - Q[i, j]**2
        M = np.eye(N) - ((1 + Q[j, j]) * np.outer(W[i], W[i]) + (1 + Q[i, i]) * np.outer(W[j], W[j]) - Q[i, j] * (np.outer(W[i], W[j]) + np.outer(W[j], W[i]))) / D
        exact[i*N:(i+1)*N, j*N:(j+1)*N] = 2 / (np.pi * np.sqrt(D)) * M

print("max difference", np.abs(guess - exact).max(), "largest entry", np.abs(exact).max())
