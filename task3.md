AI Usage Documentation - Part 3 (ChaoS Finite Fractal)

Prompt 1 (Fractal choice and construction method): "I want to implement the fractal from Shekhar Chandra's 'ChaoS' project (shakes76.github.io/ChaoS) for my COMP3710 lab. I don't have the exact source code, only the project page. Find how the fractal is actually constructed mathematically so I can reimplement it properly in PyTorch, not guess at it."

AI Output/Reasoning 1: The AI searched for the original ChaoS paper (Chandra et al., IEEE TIP 2018) and a follow-up paper (White, Crozier & Chandra 2021) that explains the fractal's construction and proves why it is self-similar. From this it extracted the actual method: generate the Farey sequence of order N, map each fraction to a direction vector, reflect via 8-fold symmetry, sort by distance from the origin, keep the R closest vectors (Katz criterion), and generate each vector's periodic line modulo N. The union of these lines is the fractal.

Prompt 2 (Vectorized PyTorch implementation): "Implement this as a single vectorized PyTorch computation - generate all R periodic lines across all N points on each line in one operation, no per-line or per-pixel Python loop, GPU-capable."

AI Output/Reasoning 2: The AI represented the R chosen vectors as two 1D tensors (a, b) and used broadcasting between the vector tensor and a multiples tensor k = 0..N-1 to compute all line points in one outer-product-style operation: xs = (k * a) % N, ys = (k * b) % N, each of shape (R, N), then wrote all points to a boolean grid at once via advanced indexing.

Issues Encountered & Modifications:

Missing exact Katz criterion: The lab source doesn't give a closed-form value for R (number of lines) beyond the general formula involving the sum of projections, which requires knowing the projection angles in advance - circular. I approximated R as ~0.39*N, matching the ratio used in the paper's own worked example (N=97, R=38). This is noted here as an approximation rather than an exact reproduction of the Katz-optimal R.
Choosing grid size N: The finite Radon transform lines are only guaranteed to tile the grid correctly when N is prime, so I had to explicitly pick a prime N (509) rather than an arbitrary size.
Validating correctness: Since I don't have the original source to compare against directly, I cross-checked the output using the box-counting fractal dimension. The paper reports a measured dimension of 1.79 for their N=257 version. My implementation independently produced 1.796 at N=509, which is a strong sanity check that the construction is faithful to the original.

Substantial analysis performed (per lab requirement):

Full-pattern render plus a zoomed-in region showing the repeated, self-similar circular structure described in the paper (small copies of the central circle pattern recurring along the diagonals).
Box-counting fractal dimension estimate, cross-validated against the published literature value for the same fractal family.

References used (not reproduced verbatim, paraphrased for method extraction):

Chandra, S. S. et al. "Chaotic Sensing." IEEE Transactions on Image Processing, 27(12), 2018. https://doi.org/10.1109/TIP.2018.2864918
White, J. M., Crozier, S. & Chandra, S. S. "Bespoke Fractal Sampling Patterns for Discrete Fourier Space via the Kaleidoscope Transform." 2021. arXiv:2108.00639