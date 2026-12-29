"""Hidden Mathematics Volume 1, Chapter 1 expanded companion.
Original teaching code. Synthetic inputs only. No clinical, forensic or
financial decision is made by this code.
Mapping: legacy releases/volume-01-1.2.0 V1C01 and Smart AI
volume-01-1.3.0-smart-ai V1C01-SMART01 (cosine 0.96 example).
"""
import numpy as np

def dot_cosine(q, candidate):
    q = np.asarray(q, dtype=float); c = np.asarray(candidate, dtype=float)
    dot = float(np.dot(q, c))
    cosine = dot / (np.linalg.norm(q) * np.linalg.norm(c))
    return dot, round(float(cosine), 2)

def solve_example():
    return np.linalg.solve(np.array([[2.,1.],[1.,2.]]), np.array([8.,7.]))

def pca_variance_share(singular_values):
    s = np.asarray(singular_values, dtype=float)
    return float(s[0]**2 / np.sum(s**2))

def discounted_return(rewards, gamma=0.9):
    return float(sum((gamma**i)*r for i, r in enumerate(rewards)))

def reflection_demo():
    memory = []
    first = 3 * 4 + 4 * 3
    memory.append("Check each product before adding: 12 + 12 = 24.")
    return first, memory[0]

if __name__ == "__main__":
    q = np.array([3, 4])
    for candidate in [np.array([4, 3]), np.array([1, 0])]:
        dot, cosine = dot_cosine(q, candidate)
        print(int(dot), cosine)
    print("solution", solve_example().tolist())
    print("pca_share", round(pca_variance_share([4, 2]), 2))
    print("return", discounted_return([10, 0, 20], 0.9))
