
"""
ChaoS Finite Fractal (PyTorch, GPU-accelerated)
COMP3710 Lab 1 - Part 3
 
Reimplementation of the "fractal that Shakes discovered": the sampling pattern
from Chaotic Sensing (ChaoS), used for fractal undersampling of k-space in MRI.
 
Reference:
  Chandra, S. S.; Ruben, G.; Jin, J.; Li, M.; Kingston, A.; Svalbe, I. & Crozier, S.
  "Chaotic Sensing", IEEE Transactions on Image Processing, 27(12), 2018.
  https://doi.org/10.1109/TIP.2018.2864918
 
Construction method (as described in the follow-up paper explaining the fractal's
self-similarity, White, Crozier & Chandra, "Bespoke Fractal Sampling Patterns for
Discrete Fourier Space via the Kaleidoscope Transform", 2021):
 
1. Generate the Farey sequence of order N (irreducible fractions a/b, 0<=a<=b<=N).
   Each fraction a/b maps to a direction vector (b, a) in the first octant.
2. Reflect these vectors through 8-fold symmetry to cover all directions around
   the origin on an N x N grid (N prime).
3. Sort the vectors by their Euclidean distance from the origin and keep the R
   closest (R chosen via the Katz criterion for minimal sampling; here
   approximated as R ~ 0.39*N, matching the ratio used in the original paper's
   N=97, R=38 example).
4. Each chosen vector (a, b) defines a periodic line through the origin: the set
   of points {(k*a mod N, k*b mod N) : k = 0 ... N-1} -- a line in the finite
   (discrete) Radon transform sense, wrapping around the grid.
5. The union of all R periodic lines forms the fractal sampling pattern.
 

"""
 
import torch
import numpy as np
import matplotlib.pyplot as plt
from math import gcd
 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
 
def farey_vectors(N):
    """All direction vectors from the Farey sequence of order N, reflected
    through 8-fold octant symmetry to cover the full circle of directions."""
    vectors = set()
    for b in range(1, N + 1):
        for a in range(0, b + 1):
            if gcd(a, b) == 1:
                for va, vb in [(a, b), (b, a), (-a, b), (-b, a),
                               (-a, -b), (-b, -a), (a, -b), (b, -a)]:
                    vectors.add((va, vb))
    return vectors
 
 
def build_chaos_fractal(N, R):
    """Construct the ChaoS finite fractal on an N x N grid using the R Farey
    vectors closest to the origin. All periodic-line generation is done as a
    single vectorized PyTorch operation across all R lines and all N points
    on each line simultaneously (no per-pixel Python loop).
    """
    vectors = farey_vectors(N)
    chosen = sorted(vectors, key=lambda t: t[0] ** 2 + t[1] ** 2)[:R]
 
    a = torch.tensor([v[0] for v in chosen], device=device, dtype=torch.long)
    b = torch.tensor([v[1] for v in chosen], device=device, dtype=torch.long)
    k = torch.arange(N, device=device, dtype=torch.long)
 
    # Outer product over (R vectors) x (N multiples) computed in one shot
    xs = (k.unsqueeze(0) * a.unsqueeze(1)) % N   # shape (R, N)
    ys = (k.unsqueeze(0) * b.unsqueeze(1)) % N   # shape (R, N)
 
    grid = torch.zeros((N, N), device=device, dtype=torch.bool)
    grid[xs.flatten(), ys.flatten()] = True
    return grid.cpu().numpy(), len(chosen)
 
 
def box_counting_dimension(binary_grid, box_sizes=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)):
    """Standard box-counting (Minkowski-Bouligand) dimension estimate: count
    occupied boxes at each scale, fit log(N boxes) vs log(1/box size)."""
    sizes = [s for s in box_sizes if s < min(binary_grid.shape) // 2]
    counts = []
    for box in sizes:
        h, w = binary_grid.shape
        h_trim, w_trim = h - (h % box), w - (w % box)
        trimmed = binary_grid[:h_trim, :w_trim]
        reshaped = trimmed.reshape(h_trim // box, box, w_trim // box, box)
        counts.append(reshaped.any(axis=(1, 3)).sum())
 
    log_inv_size = np.log(1.0 / np.array(sizes, dtype=float))
    log_count = np.log(np.array(counts, dtype=float))
    D, c = np.polyfit(log_inv_size, log_count, 1)
    return D, sizes, counts
 
 
if __name__ == "__main__":
    N = 509          # prime grid size
    R = int(0.39 * N)  # Katz-criterion approximation (matches original paper's ratio)
 
    grid, n_lines = build_chaos_fractal(N, R)
    print(f"Grid: {N}x{N}, periodic lines used: {n_lines}, filled fraction: {grid.mean():.4f}")
 
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
 
    axs[0].imshow(grid, cmap='gray')
    axs[0].set_title(f"ChaoS Finite Fractal (N={N}, R={n_lines})")
    axs[0].axis('off')
 
    # Zoom into a region near the centre to reveal the self-similar,
    # repeated circular structure described in the paper
    c = N // 2
    half = N // 6
    zoom = grid[c - half:c + half, c - half:c + half]
    axs[1].imshow(zoom, cmap='gray')
    axs[1].set_title("Zoomed region (self-similar repeated circles)")
    axs[1].axis('off')
 
    plt.tight_layout()
    plt.savefig("chaos_fractal.png", dpi=150)
    plt.show()
 
    # Fractal dimension analysis
    D, sizes, counts = box_counting_dimension(grid)
    print(f"Estimated box-counting dimension: {D:.3f}")
    print("Published value for this fractal (Chandra et al. 2018, N=257): D = 1.79")
 
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.plot(np.log(1.0 / np.array(sizes)), np.log(counts), 'o-')
    ax2.set_xlabel("log(1 / box size)")
    ax2.set_ylabel("log(N boxes covering fractal)")
    ax2.set_title(f"Box-counting fit: D \u2248 {D:.3f}")
    plt.tight_layout()
    plt.savefig("box_counting_fit.png", dpi=150)
    plt.show()