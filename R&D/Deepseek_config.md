Building the DeepSeek model from scratch involves implementing its core innovations: **Multi-head Latent Attention (MLA)** and the **DeepSeekMoE** Mixture-of-Experts architecture, along with setting crucial hyperparameters.

Here are the key configuration parameters and architectural details, primarily based on the **DeepSeek-V2** and **DeepSeek-V3** releases.

## 1. Core Transformer & Model Configuration 🧱

These parameters define the basic structure and dimensions of your DeepSeek-like model. The values for **DeepSeek-V3** (the larger and more recent version) are provided as a target.

| Parameter | Description | DeepSeek-V3 Target Value |
| :--- | :--- | :--- |
| **`vocab_size`** | Number of unique tokens in the tokenizer. | $\approx 102,400$ |
| **`hidden_size` ($d_{model}$)** | Dimension of the hidden state and token embeddings. | $7,168$ |
| **`num_hidden_layers` ($N_{layer}$)** | Total number of transformer blocks (layers). | $61$ |
| **`max_position_embeddings`** | Maximum context length the model is trained to support. | $128,000$ tokens |
| **`hidden_act`** | The non-linear activation function used (e.g., within FFN/MoE). | **SiLU** (Sigmoid Linear Unit) |
| **`norm_eps`** | Epsilon for the RMS Layer Normalization ($\text{RMSNorm}$). | $1e-6$ |
| **`rope_theta`** | Base frequency for Rotary Position Embeddings (RoPE). | $10,000.0$ |

---

## 2. DeepSeekMoE (Mixture-of-Experts) 👥

The MoE design is crucial for DeepSeek's scale and efficiency, selectively activating parameters. The model uses a combination of **Shared Experts** (always active) and **Routed Experts** (dynamically selected).

| MoE Component | Description | DeepSeek-V3 Target Value |
| :--- | :--- | :--- |
| **Total Parameters** | Total size of the model weights (most are inactive). | $671$ Billion |
| **Active Parameters/Token** | Number of parameters involved in one forward pass. | $37$ Billion |
| **`moe_layer_freq`** | Frequency of MoE layers (e.g., 1 means every layer is MoE). | $1$ (Every layer uses MoE after the initial dense layers) |
| **`n_shared_experts` ($N_s$)** | Number of experts always activated for every token. | $128$ |
| **`n_routed_experts` ($N_r$)** | Total number of experts in the pool for routing. | $2,048$ |
| **`num_experts_per_tok` ($k$)** | The top-K number of routed experts selected per token. | $8$ |
| **`moe_intermediate_size` ($d_{exp}$)** | Intermediate dimension of each MoE expert's MLP. | $\approx 2,048$ |
| **Load Balancing** | Strategy to ensure even expert utilization. | **Auxiliary-Loss-Free** Strategy |

> **Implementation Note:** You must implement a **Gating Network (Router)** that takes the token's hidden state and outputs scores to select the top-k routed experts.

---

## 3. Multi-head Latent Attention (MLA) 💡

MLA replaces standard Multi-Head Attention to drastically reduce the **Key-Value (KV) cache** size during inference, which is critical for long contexts.

| MLA Component | Description | DeepSeek-V3 Target Value |
| :--- | :--- | :--- |
| **`num_attention_heads` ($N_h$)** | Total number of attention heads. | $128$ |
| **`head_dim` ($d_h$)** | The dimension of each attention head. | $128$ |
| **`kv_comp_dim` ($d_c$)** | The low-rank dimension for compressed Key/Value latent vector. | $\approx 512$ |
| **Low-Rank KV Compression** | The mechanism to compress the full K/V vectors into a latent vector $C_{KV} \in \mathbb{R}^{d_c}$ for caching. | **Low-Rank Joint Compression** |
| **`qk_rope_head_dim` ($d^R_h$)** | The dimension of the head dedicated to Decoupled RoPE. | $64$ |

> **Implementation Note:** Instead of projecting the hidden state $h$ to $K$ and $V$ matrices, you project it to a compressed latent vector $C_{KV} \in \mathbb{R}^{d_c}$. Only $C_{KV}$ is cached. The full $K$ and $V$ vectors are then recovered from $C_{KV}$ using an up-projection matrix (similar to LoRA principles) only when needed for attention computation.

---

## 4. Training Hyperparameters (Example) ⚙️

| Parameter | Description | Typical/DeepSeek-V3 Value |
| :--- | :--- | :--- |
| **Optimizer** | | **AdamW** ($\beta_1=0.9, \beta_2=0.95$, $\text{weight\_decay}=0.1$) |
| **Learning Rate (LR)** | | Cosine decay schedule after a linear warm-up. $\text{LR}_{max} \approx 2.2 \times 10^{-4}$ |
| **Precision** | Data format for computation/storage. | $\text{bfloat16}$ or $\text{FP8}$ |
| **Sequence Length** | Maximum length used during the bulk of pre-training. | $4,096$ tokens (extended to $128K$ later) |

To successfully build this architecture, you must focus on the correct implementation of the sparse computation in **DeepSeekMoE** and the memory-efficient attention mechanism of **MLA**.

Would you like a simplified overview of the **mathematical process** for the Low-Rank KV Compression in MLA?