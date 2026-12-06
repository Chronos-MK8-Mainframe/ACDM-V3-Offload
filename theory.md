# Anchor-Compressed Delta Models (ACDM): Mathematical Theory & Foundations

## 1. Introduction and Problem Formulation

Deep Diffusion Transformers (DiTs)—exemplified by architectures such as NVIDIA Cosmos, MOSS-Image / Wan2.1, Flux.1, and Qwen-Image-2.1—have emerged as state-of-the-art generative backbones for continuous-domain synthesis. These models scale to billions of parameters distributed over tens of repeated, structurally homogeneous transformer blocks.

Standard post-training compression techniques suffer from two fundamental theoretical limitations when applied to DiTs:

1. **Independent Matrix Quantization (PTQ, AWQ, GPTQ, GGUF Q4):** Traditional methods treat each weight tensor $W_l \in \mathbb{R}^{m \times k}$ as an isolated entity. The full dynamic range $[\min(W_l), \max(W_l)]$ is discretized into a low-bit grid. Consequently, the high-energy direct-current (DC) structural component of the weight tensor incurs quantization noise. In diffusion models, this noise accumulates across $T \in [20, 50]$ sequential numerical ODE/SDE integration steps, manifesting as color banding, structural collapse, and trajectory divergence.
2. **Low-Rank Factorization (SVD, LoRA, PEFT):** Low-rank matrix approximations assume rapid exponential decay of the singular value spectrum ($\sigma_1 \gg \sigma_2 \gg \dots \gg \sigma_r$). However, empirical analysis of modern diffusion transformers reveals heavy-tailed singular value distributions. Truncating to ranks $r \in [16, 64]$ to achieve substantial compression incurs catastrophic relative reconstruction errors ($>18\text{--}30\%$).

**ACDM (Anchor-Compressed Delta Models)** addresses this problem by exploiting **cross-layer depth redundancy** across coherent functional regimes. By decomposing weight families into a shared high-precision continuous foundation anchor $X^*$ (preserving the DC structural manifold) and localized, micro-scaled residual perturbations $\Delta_i$, ACDM restricts quantization noise strictly to low-amplitude, zero-mean high-frequency components.

---

## 2. Mathematical Formulation of ACDM

### 2.1 Depth Regimes and Phase Segmentation

Consider a deep transformer consisting of $L$ sequential blocks. Let $\mathcal{T}$ denote a family of linear projection operators occurring at each block (e.g., self-attention query projection $W_Q^{(l)}$, key projection $W_K^{(l)}$, value projection $W_V^{(l)}$, output projection $W_O^{(l)}$, or feed-forward network expansions $W_{\text{FFN}}^{(l)}$).

The network depth $\{0, 1, \dots, L-1\}$ is partitioned into $K$ disjoint functional phases:

$$\{0, 1, \dots, L-1\} = \bigcup_{p=1}^K \mathcal{P}_p, \quad \mathcal{P}_i \cap \mathcal{P}_j = \emptyset \quad \forall i \neq j$$

In DiT architectures, empirical change-point detection establishes three distinct depth regimes:
- **Phase 1 (Input Adaptation Regime, $\mathcal{P}_1$):** Early blocks (e.g., blocks $0 \le l < l_1$). Responsible for patch projection, high-frequency spatial feature induction, and multimodal conditioning alignment. Highly sensitive to perturbation; preserved in **100% lossless precision** ($\hat{W}_l = W_l$).
- **Phase 2 (Core Latent Transformation Regime, $\mathcal{P}_2$):** Deep middle blocks (e.g., blocks $l_1 \le l < l_2$, comprising $60\text{--}80\%$ of total depth). Exhibits near-isometric cross-layer functional mappings with high inter-layer correlation ($\text{CosSim} > 0.85$). Compressed via ACDM.
- **Phase 3 (Output Refinement Regime, $\mathcal{P}_3$):** Late blocks (e.g., blocks $l_2 \le l < L$). Specializes in decoding denoised latents into final sample representations. Compressed via dedicated Phase 3 anchors.

#### Phase Boundary Detection via Consecutive Cosine Similarity
The transition boundaries $l_1, l_2$ are identified via the consecutive layer cosine similarity metric:

$$\rho(l, l+1) = \frac{\langle \text{vec}(W_l), \text{vec}(W_{l+1}) \rangle}{\|W_l\|_F \, \|W_{l+1}\|_F} = \frac{\sum_{a=1}^m \sum_{b=1}^k W_l(a,b) W_{l+1}(a,b)}{\sqrt{\sum_{a,b} W_l(a,b)^2} \sqrt{\sum_{a,b} W_{l+1}(a,b)^2}}$$

A boundary is signaled when $\rho(l, l+1)$ drops significantly below the moving average:

$$l^* = \left\{ l \;\middle|\; \rho(l, l+1) < \mu_\rho - \alpha \cdot \sigma_\rho \right\}$$

where $\mu_\rho$ and $\sigma_\rho$ are the mean and standard deviation of consecutive layer similarities across the transformer backbone.

---

### 2.2 Optimal Phase Anchor Derivation

Let $\{A_1, A_2, \dots, A_n\} \subset \mathbb{R}^{m \times k}$ denote a set of $n$ weight matrices corresponding to a specific projection type within a phase $\mathcal{P}_p$ ($n = |\mathcal{P}_p|$).

We formulate the identification of the shared phase anchor $X^* \in \mathbb{R}^{m \times k}$ as the variational minimization of total squared Frobenius divergence across all layer instances:

$$X^* = \arg\min_{X \in \mathbb{R}^{m \times k}} \mathcal{J}(X), \quad \text{where } \mathcal{J}(X) = \frac{1}{2n} \sum_{i=1}^n \|A_i - X\|_F^2$$

Expanding the Frobenius norm $\|M\|_F^2 = \operatorname{Tr}(M^T M)$:

$$\mathcal{J}(X) = \frac{1}{2n} \sum_{i=1}^n \sum_{a=1}^m \sum_{b=1}^k \left( A_i(a,b) - X(a,b) \right)^2$$

Computing the partial derivative with respect to an arbitrary element $X(a,b)$ and setting it to zero:

$$\frac{\partial \mathcal{J}}{\partial X(a,b)} = -\frac{1}{n} \sum_{i=1}^n \left( A_i(a,b) - X(a,b) \right) = 0$$

$$\sum_{i=1}^n X(a,b) = \sum_{i=1}^n A_i(a,b) \implies n X(a,b) = \sum_{i=1}^n A_i(a,b)$$

$$X^* = \frac{1}{n} \sum_{i=1}^n A_i$$

**Theorem 1 (Centroid Variance Optimality):** The arithmetic mean $X^*$ is the unique global minimum of $\mathcal{J}(X)$ in $\mathbb{R}^{m \times k}$, and simultaneously eliminates all first-order linear drift across the ensemble.

*Proof:* The Hessian matrix $\nabla^2 \mathcal{J}(X) = I_{m \times k} \succ 0$ is strictly positive definite everywhere, guaranteeing strict convexity and uniqueness of the global minimizer $X^*$.

---

### 2.3 Residual Delta Decomposition & Ensemble Properties

Given the optimal anchor $X^*$, each layer's parameterization is decomposed into:

$$A_i = X^* + \Delta_i, \quad i \in \{1, \dots, n\}$$

$$\Delta_i = A_i - X^*$$

#### Fundamental Properties of $\Delta_i$:
1. **Zero-Mean Ensemble Invariant:**
   $$\sum_{i=1}^n \Delta_i = \sum_{i=1}^n \left( A_i - \frac{1}{n}\sum_{j=1}^n A_j \right) = \sum_{i=1}^n A_i - \sum_{j=1}^n A_j = \mathbf{0}_{m \times k}$$
2. **Variance Reduction:**
   Let $\sigma^2(A) = \frac{1}{n \cdot m \cdot k} \sum_{i=1}^n \|A_i - \bar{A}_{\text{global}}\|_F^2$ denote the total parameter variance across the ensemble. By separating $X^*$ from $\Delta_i$, the total Frobenius energy decomposes orthogonally:
   $$\sum_{i=1}^n \|A_i\|_F^2 = n \|X^*\|_F^2 + \sum_{i=1}^n \|\Delta_i\|_F^2$$
   Because $\|X^*\|_F^2 > 0$, the aggregate energy of the residual tensors satisfies:
   $$\sum_{i=1}^n \|\Delta_i\|_F^2 = \sum_{i=1}^n \|A_i\|_F^2 - n \|X^*\|_F^2 < \sum_{i=1}^n \|A_i\|_F^2$$
   Empirically across DiT backbones, the anchor captures between $60\%$ and $85\%$ of the total Frobenius norm energy, reducing the standard deviation of elements to be quantized:
   $$\sigma(\Delta_i) \approx (0.35 \text{ to } 0.60) \cdot \sigma(A_i)$$

---

### 2.4 V3 Shift: High-Accuracy Block-32 INT8 Residuals & Async RAM-to-VRAM Streaming

In **ACDM V3**, the primary design goal shifts from minimizing checkpoint disk size via lossy INT4 to **maximizing generative accuracy while minimizing active VRAM via asynchronous System-RAM offloading**:

1. **Block-32 Symmetric INT8 Residual Quantization ($\mathcal{Q}_8$):**
   Instead of 15 quantization levels (`[-8, 7]` in INT4), residuals $\Delta_i = A_i - X^*$ are quantized to **255 symmetric signed 8-bit levels** (`[-127, 127]`):
   $$s_j = \frac{\max_{1 \le t \le 32} |b_{j,t}| + \epsilon}{127.0}, \qquad q_{j,t} = \operatorname{clamp}\left(\left\lfloor \frac{b_{j,t}}{s_j} \right\rceil, -127, 127\right)$$
   Because $\mathbb{E}[e^2] \propto \frac{1}{(2^b - 1)^2}$, moving from $b=4$ to $b=8$ reduces per-element quantization noise power by $(255 / 15)^2 = \mathbf{289\times}$, lowering per-layer relative Frobenius error on Cosmos DiT 4B from ~9.57% down to **0.636%** (**99.9980% cosine similarity**).

2. **PCIe Bandwidth Amplification via VRAM-Resident Anchors:**
   Streaming raw `BF16` weights over PCIe requires transferring $2 \cdot K \cdot N$ bytes per layer every denoising step. By keeping the shared phase anchors $X^*$ ($264\text{ MB}$ total on Cosmos DiT 4B) pinned in VRAM and streaming only `delta_int8` ($1 \text{ byte/element}$) + `delta_scales` ($0.0625 \text{ bytes/element}$) from a contiguous page-locked host buffer (`cudaHostAlloc`), PCIe H2D traffic is cut nearly in half ($\approx 70.1\text{ MB}$/block) and overlapped behind Tensor Core compute using a 2-slot VRAM ring buffer and dedicated CUDA copy stream.

3. **Lossless `BF16`/`FP16` Streaming Fallback:**
   The same double-buffered DMA engine supports `lossless_bf16_offload` for 100% bit-exact (`0.0` weight error) execution when maximum fidelity is required.

---

## 3. Theoretical Analysis & Comparative Bounds

### 3.1 Quantization Noise Bounds: ACDM vs. Standard Uniform PTQ

Consider a weight tensor $W \in \mathbb{R}^{m \times k}$ quantized to $b$ bits ($b=4$). Under standard high-resolution quantization theory, the quantization error $e = \hat{w} - w$ is modeled as a zero-mean uniform random variable over the quantization bin $[-\frac{\Delta}{2}, \frac{\Delta}{2}]$.

The expected error variance per element is:

$$\mathbb{E}[e^2] = \frac{\Delta^2}{12} = \frac{1}{12} \left( \frac{2 \cdot \max |w|}{2^b - 1} \right)^2$$

Now, compare the error energy under **Direct 4-bit PTQ** versus **ACDM 4-bit Quantization**:

1. **Direct PTQ:**
   $$e_{\text{direct}} = \mathcal{Q}_4(A_i) - A_i \implies \mathbb{E}[\|e_{\text{direct}}\|_F^2] \propto \sum_j \left( \max_{t \in \mathbf{b}_j} |A_{i,j,t}| \right)^2$$
2. **ACDM Quantization:**
   Because $X^*$ is preserved in lossless FP16/BF16, the total error reduces strictly to the delta quantization noise:
   $$e_{\text{ACDM}} = \hat{A}_i - A_i = (X^* + \mathcal{Q}_4(\Delta_i)) - (X^* + \Delta_i) = \mathcal{Q}_4(\Delta_i) - \Delta_i$$
   $$\mathbb{E}[\|e_{\text{ACDM}}\|_F^2] \propto \sum_j \left( \max_{t \in \mathbf{b}_j} |\Delta_{i,j,t}| \right)^2$$

**Theorem 2 (Noise Attenuation Bound):** Because $\Delta_i = A_i - X^*$, the expected Frobenius error is bounded by the residual dynamic range:

$$\frac{\mathbb{E}[\|e_{\text{ACDM}}\|_F^2]}{\mathbb{E}[\|e_{\text{direct}}\|_F^2]} \approx \left( \frac{\sigma(\Delta_i)}{\sigma(A_i)} \right)^2 < 1$$

Across empirical DiT benchmarks, $\left(\frac{\sigma(\Delta)}{\sigma(A)}\right)^2 \approx 0.15\text{--}0.35$. This represents an **inherent $65\%\text{--}85\%$ reduction in total quantization noise power** relative to direct INT4 quantization.

---

### 3.2 Spectral Analysis: Why Low-Rank Factorization (SVD / LoRA) Fails

An intuitive alternative to delta quantization is low-rank decomposition of the residuals or the base matrices (Inverted LoRA):

$$A_i \approx X^* + U_i V_i^T, \quad U_i \in \mathbb{R}^{m \times r}, \quad V_i \in \mathbb{R}^{k \times r}$$

By the Eckart-Young-Mirsky Theorem, the optimal rank-$r$ approximation in Frobenius norm is obtained via Singular Value Decomposition (SVD):

$$\Delta_i = \sum_{j=1}^{\min(m,k)} \sigma_j \, \mathbf{u}_j \mathbf{v}_j^T \implies \min_{\operatorname{rank}(R) \le r} \|\Delta_i - R\|_F^2 = \sum_{j=r+1}^{\min(m,k)} \sigma_j^2$$

#### Storage Comparison for Rank-$r$ SVD vs. Block-32 INT4:
For an $m \times k$ matrix (e.g., $2048 \times 2048$, with $m \cdot k = 4.19 \times 10^6$ parameters):
- **INT4 Block-32:** Requires $0.5 \text{ bytes/weight} + \frac{2}{32} \text{ bytes/weight} = 0.5625 \text{ bytes/weight} \approx 2.36 \text{ MB}$.
- **LoRA at FP16:** Storing $U_i \in \mathbb{R}^{m \times r}$ and $V_i \in \mathbb{R}^{r \times k}$ requires:
  $$\text{Storage}_{\text{LoRA}} = 2 \cdot (m \cdot r + r \cdot k) \text{ bytes} = 2 \cdot r \cdot (m + k) \text{ bytes}$$
  Equating storage: $2 \cdot r \cdot (2048 + 2048) = 2.36 \times 10^6 \implies r \approx 288$.
  For small LoRA budgets ($r=16$ or $r=32$):
  $$\text{Storage at } r=32: 2 \cdot 32 \cdot 4096 = 262 \text{ KB (high compression)}$$

However, examining the empirical singular value decay reveals why SVD fails:

```
Singular Value Spectrum Decay:
  Layer Dimension: 2048 x 2048
  SVD Rank r=16:  Relative Error = 34.2%  (Cosine Sim: ~92.0%)
  SVD Rank r=32:  Relative Error = 27.5%  (Cosine Sim: ~95.1%)
  SVD Rank r=64:  Relative Error = 20.8%  (Cosine Sim: ~97.3%)
  SVD Rank r=128: Relative Error = 14.1%  (Cosine Sim: ~98.8%)
  -------------------------------------------------------------
  ACDM INT4:      Relative Error = 1.29%  (Cosine Sim: >99.5%)
```

**Conclusion:** Deep transformer weight matrices are numerically full-rank with heavy spectral tails. Truncating the spectrum discards crucial orthogonal subspaces. In contrast, **Block-32 INT4 preserves 100% of the rank (all $\min(m,k)$ dimensions remain active)**, perturbing singular values only by bounded micro-scale noise.

---

### 3.3 Bilinear Diagonal Scaling Analysis

Another hypothesis tested was diagonal channel scaling:

$$A_i \approx P_i \, X^* \, Q_i, \quad P_i = \operatorname{diag}(\mathbf{p}_i) \in \mathbb{R}^{m \times m}, \quad Q_i = \operatorname{diag}(\mathbf{q}_i) \in \mathbb{R}^{k \times k}$$

While diagonal scaling achieves substantial theoretical compression ($\mathcal{O}(m+k)$ parameters per layer), the optimal Frobenius solution yields:

$$\min_{\mathbf{p}_i, \mathbf{q}_i} \|A_i - \operatorname{diag}(\mathbf{p}_i) X^* \operatorname{diag}(\mathbf{q}_i)\|_F^2 \implies \text{Relative Error} \approx 38.6\%\text{--}44.2\%$$

Because inter-layer transformations involve coordinate rotations and feature re-combinations rather than pure element-wise channel rescale, diagonal approximations lack the expressive capacity required for high-fidelity generation.

---

## 4. Information-Theoretic Storage & Bitrate Efficiency

Let $n$ denote the number of layers in a phase group $\mathcal{P}$, with each matrix of dimensions $m \times k$.

### 4.1 Parameter Bitrate Derivation

1. **Uncompressed Base (FP16 / BF16):**
   $$S_{\text{raw}} = n \cdot m \cdot k \cdot 16 \text{ bits}$$
2. **ACDM Model Representation:**
   - 1 Shared Anchor $X^*$: $m \cdot k \cdot 16$ bits
   - $n$ Quantized Delta Matrices: $n \cdot m \cdot k \cdot 4$ bits
   - $n$ Block-32 Scale Vectors: $n \cdot \left(\frac{m \cdot k}{B}\right) \cdot 16$ bits

The total storage in bits is:

$$S_{\text{ACDM}} = m \cdot k \cdot 16 + n \cdot m \cdot k \cdot \left( 4 + \frac{16}{B} \right)$$

Dividing by the total number of parameters $n \cdot m \cdot k$:

$$b_{\text{eff}} = \frac{S_{\text{ACDM}}}{n \cdot m \cdot k} = \frac{16}{n} + 4 + \frac{16}{B} \quad \text{bits per weight}$$

For block size $B = 32$:

$$b_{\text{eff}} = 4.50 + \frac{16}{n} \quad \text{bits per weight}$$

#### Scaling Behavior with Ensemble Size $n$:
$$\lim_{n \to \infty} b_{\text{eff}} = 4.50 \text{ bits/weight}$$

| Phase Depth $n$ | Anchor Overhead ($\frac{16}{n}$) | Effective Bits/Weight | Compression Ratio vs. FP16 |
| :---: | :---: | :---: | :---: |
| $n = 4$ | 4.00 bits | 8.50 bits | $1.88\times$ (46.9% saved) |
| $n = 8$ | 2.00 bits | 6.50 bits | $2.46\times$ (59.4% saved) |
| $n = 16$ (Cosmos Core) | 1.00 bit | **5.50 bits** | **$2.91\times$ (65.6% saved)** |
| $n = 22$ (Qwen Core) | 0.73 bits | **5.23 bits** | **$3.06\times$ (67.3% saved)** |
| $n = 30$ (MOSS Core) | 0.53 bits | **5.03 bits** | **$3.18\times$ (68.6% saved)** |

When factoring in pristine input layers ($\mathcal{P}_1$), output projections, norms, and embeddings, the net end-to-end model file size reduction is **$45.9\%$ on Cosmos DiT 4B** and **$1.29\text{ GB}$ on MOSS-Image 5.08B**.

---

## 5. Diffusion ODE / SDE Trajectory Stability Analysis

Diffusion models synthesize images by reversing a stochastic differential equation (SDE) or probability flow ordinary differential equation (ODE):

$$\frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = f(\mathbf{x}_t, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$$

In empirical parameterization (e.g., Velocity formulation $v$-prediction or Flow Matching), the neural network parameterizes the vector field:

$$\frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = v_\theta(\mathbf{x}_t, t)$$

Solving this equation from $t = 1$ to $t = 0$ via a numerical integrator (Euler, Heun, or higher-order Runge-Kutta / DPM-Solver) with step size $h_k = t_{k-1} - t_k$:

$$\mathbf{x}_{k-1} = \mathbf{x}_k + h_k \cdot \Phi(v_\theta; \mathbf{x}_k, t_k)$$

### 5.1 Sensitivity to Weight Perturbations & Error Propagation

Let $W$ be the true weight manifold and $\hat{W} = W + E$ be the quantized approximation. The instantaneous vector field error is:

$$\delta v(\mathbf{x}, t) = v_{\hat{W}}(\mathbf{x}, t) - v_W(\mathbf{x}, t) \approx J_W v(\mathbf{x}, t) \cdot E$$

where $J_W v$ is the Jacobian of the model output with respect to weights. Over $K$ integration steps, the trajectory deviation accumulates:

$$\mathbf{x}_0^{\text{quant}} - \mathbf{x}_0^{\text{true}} \approx \sum_{k=1}^K h_k \cdot \mathcal{M}_{k \to 0} \, \delta v(\mathbf{x}_k, t_k)$$

where $\mathcal{M}_{k \to 0}$ is the state transition operator of the linearized reverse ODE.

#### DC Structural Bias vs. Zero-Mean Perturbation:
Decompose the error tensor into its spatial mean (DC component) and zero-mean variation:

$$E = \bar{E}_{\text{DC}} + \tilde{E}_{\text{AC}}, \quad \bar{E}_{\text{DC}} = \mathbb{E}[E], \quad \mathbb{E}[\tilde{E}_{\text{AC}}] = \mathbf{0}$$

- **Under Naive INT4:** The non-linear asymmetric distribution of weights induces a non-zero DC bias:
  $$\|\bar{E}_{\text{DC}}\| > 0$$
  A persistent DC bias acts as a constant drift term in the vector field:
  $$\frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = v(\mathbf{x}_t, t) + \mathbf{c}_{\text{drift}}$$
  Integrated over 30 steps, $\mathbf{c}_{\text{drift}}$ pulls latents away from the natural data manifold, causing global luminance shifts, color banding, and facial deformation.
- **Under ACDM:** Because the shared anchor $X^*$ is exact, and block-quantized residuals have symmetric rounding boundaries:
  $$\mathbb{E}[e_{\text{ACDM}}] = \mathbb{E}[\mathcal{Q}_4(\Delta_i) - \Delta_i] = \mathbf{0} \implies \bar{E}_{\text{DC}} = \mathbf{0}$$
  The remaining perturbation $\tilde{E}_{\text{AC}}$ is strictly zero-mean, high-frequency spatial noise. The contractive dynamics of the diffusion vector field around manifold attractors naturally dampens zero-mean perturbations, maintaining crisp edges and pristine facial geometry.

---

## 6. Advanced Integration Architectures

### 6.1 GGUF Integration & Lazy Evaluation (`LazyACDMStateDict`)

To deploy ACDM without requiring 14GB+ host RAM during checkpoint deserialization, ACDM interfaces with the standard GGUF binary container format.

```
+------------------------------------------------------------------+
| GGUF v3 Container Header & Metadata                              |
|   - acdm.compression: true                                       |
|   - acdm.anchor_precision: FP16                                  |
|   - acdm.delta_precision: Q4_0 (Block-32 INT4)                   |
+------------------------------------------------------------------+
| Pre-cached Shared Anchors (FP16, ~440 MB total in BF16)           |
|   anchors.phase2.attn.to_q.weight                                |
|   anchors.phase2.img_mlp.proj.weight                             |
|   anchors.phase3...                                              |
+------------------------------------------------------------------+
| Quantized Deltas (GGML Q4_0, Block-32 INT4)                      |
|   transformer_blocks.4.attn.to_q.weight.delta                    |
|   transformer_blocks.5.attn.to_q.weight.delta                    |
|   ...                                                            |
+------------------------------------------------------------------+
| Pristine Tensors (FP16/BF16, 100% Original Precision)            |
|   transformer_blocks.0..3.*, norms, patch_embed, llm_adapter     |
+------------------------------------------------------------------+
```

#### On-Demand Evaluation Algorithm:
Instead of decompressing all tensors into memory at initialization, `LazyACDMStateDict` acts as a virtual key-value dictionary implementing $\mathcal{O}(1)$ peak RAM usage:

$$\hat{W}_{\text{eval}}(k) = \begin{cases} 
\operatorname{Dequantize}(T_k), & \text{if } T_k \text{ is pristine} \\
X^*_{\text{cached}}[\text{phase}, \text{suffix}] + \operatorname{Dequantize}(T_k^{\text{delta}}), & \text{if } T_k \text{ is delta-compressed}
\end{cases}$$

This allows multi-gigabyte models to load on machines with modest RAM without paging to swap.

---

### 6.2 Hadamard Randomized Rotation (ConvRot / Walsh-Hadamard Transform)

In models such as MOSS-Image SFT (`int8_convrot`), activation outliers are mitigated through an online orthogonal rotation. The weight matrix is transformed prior to quantization via a block-diagonal Walsh-Hadamard matrix $H_{256} \in \mathbb{R}^{256 \times 256}$:

$$H_1 = [1], \quad H_{2k} = \frac{1}{\sqrt{2}} \begin{bmatrix} H_k & H_k \\ H_k & -H_k \end{bmatrix}, \quad H_{256} H_{256}^T = I_{256}$$

The rotated weight tensor satisfies:

$$W_{\text{rot}} = W \cdot \left( I \otimes H_{256} \right)$$

Because $H$ is an orthogonal transformation ($U U^T = I$), inner products and Euclidean distances are isometric:

$$\|W_1 \cdot H - W_2 \cdot H\|_F = \|(W_1 - W_2) H\|_F = \|W_1 - W_2\|_F$$

$$\operatorname{Tr}\left( (W_1 H)(W_2 H)^T \right) = \operatorname{Tr}(W_1 H H^T W_2^T) = \operatorname{Tr}(W_1 W_2^T)$$

**Theorem 3 (Rotational Invariance of ACDM):** The optimal ACDM anchor and residual error are invariant under orthogonal Hadamard transformation.

*Proof:*
$$X^*_{\text{rot}} = \frac{1}{n} \sum_{i=1}^n (A_i H) = \left( \frac{1}{n} \sum_{i=1}^n A_i \right) H = X^* H$$
$$\Delta_{i,\text{rot}} = A_i H - X^* H = (A_i - X^*) H = \Delta_i H$$
Thus, ACDM seamlessly integrates with ConvRot pipelines, allowing direct re-quantization back to stock `int8_tensorwise` ComfyUI execution kernels.

---

## 7. Empirical Validation & Benchmark Summary

Rigorous numerical verification scripts (`verify_int4_reconstruction.py`, `verify_moss_reconstruction.py`, `verify_qwen_acdm_gguf.py`) confirm the fidelity of ACDM across diverse diffusion architectures:

### 7.1 Quantitative Benchmark Matrix

| Architecture | Source Format | Target ACDM Format | Original Size | Compressed Size | VRAM / Disk Saved | Mean Cosine Sim | Rel. Frobenius Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA Cosmos DiT 4B** (`anima_turboV11`) | BF16 (Raw) | Lossless FP16 Anchor + Block-32 INT4 Deltas | 3.90 GB | **2.11 GB** | **1.83 GB (45.9%)** | **99.52%** | **1.29%** |
| **MOSS-Image SFT 5.08B** (`wan2.1_sft`) | ConvRot INT8 | Lossless BF16 Anchor + Block-32 INT4 Deltas | 5.04 GB | **3.75 GB** | **1.29 GB (25.6%)** | **99.59%** | **0.84%** |
| **MOSS-Image FFN Up-Gate** (50.3M params) | ConvRot INT8 | Lossless BF16 Anchor + Block-32 INT4 Deltas | 100.6 MB | **37.7 MB** | **62.9 MB (62.5%)** | **100.0%** | **0.49%** |
| **Qwen-Image-2.1 DiT** (32 Blocks) | GGUF Q4_K_M | FP16 Anchor + GGML Q4_0 Deltas | 14.2 GB | **8.1 GB** | **6.1 GB (43.0%)** | **99.71%** | **2.18%** |

### 7.2 Numerical Integrity Verification
Across all benchmarked models:
- **Tensor Count Preservation:** 100% of all state dict keys (685/685 on Cosmos, 222/222 on MOSS) are preserved or reconstructed.
- **Zero Numerical Drift in Non-Block Parameters:** Norm layers, time embeddings, multimodal cross-attention adapters, and guidance projections remain at bit-level identity with uncompressed baselines.

---

## 8. Summary of Theoretical Principles

$$\begin{aligned}
\text{\textbf{Decomposition:}} \quad & A_i = X^* + \Delta_i, \quad X^* = \frac{1}{n}\sum_{i=1}^n A_i \\
\text{\textbf{Ensemble Invariant:}} \quad & \sum_{i=1}^n \Delta_i = \mathbf{0}, \quad \sigma^2(\Delta_i) \ll \sigma^2(A_i) \\
\text{\textbf{Quantization:}} \quad & \mathcal{Q}_4(\Delta_i) = \operatorname{clamp}\left(\left\lfloor \frac{\Delta_i}{s_j} \right\rceil, -8, 7\right) \cdot s_j, \quad s_j = \frac{\max |\mathbf{b}_j|}{7} \\
\text{\textbf{Reconstruction:}} \quad & \hat{A}_i = X^*_{\text{FP16}} + \mathcal{Q}_4(\Delta_i) \\
\text{\textbf{Effective Bitrate:}} \quad & b_{\text{eff}} = 4 + \frac{16}{B} + \frac{16}{n} \quad \left(5.50 \text{ bits/weight at } n=16, B=32\right) \\
\text{\textbf{Trajectory Property:}} \quad & \mathbb{E}[\hat{A}_i - A_i] = \mathbf{0} \implies \text{Zero DC drift during ODE integration}
\end{aligned}$$

ACDM demonstrates that transformer depth can be directly compressed via structural cross-layer anchor extraction, outperforming isolated matrix quantization and low-rank factorization in both numerical fidelity and generative stability.
