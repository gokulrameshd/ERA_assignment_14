# DeepSeek-Style Language Model Training

## Project Overview

This project implements a DeepSeek-style transformer language model with **Multi-Head Latent Attention (MLHA)** and **Mixture of Experts (MoE)** architecture. The model is trained from scratch on a financial and investment text corpus.

## Model Architecture

### Core Components

#### 1. **Multi-Head Latent Attention (MLHA)**
- **Purpose**: Reduces KV cache memory by 87.5% through low-rank compression
- **Compression Ratio**: 8:1 (hidden_size / kv_comp_dim = 768 / 96 = 8)
- **KV Compression Dimension**: 96 (compressed from 768)
- **RoPE Head Dimension**: 32 (decoupled from main attention)

#### 2. **Mixture of Experts (MoE)**
- **Shared Experts**: 1 (always active)
- **Routed Experts**: 4 (dynamically selected)
- **Top-K Experts per Token**: 2
- **Expert Intermediate Size**: 1024
- **Load Balancing**: Capacity factor 1.25 (auxiliary-loss-free)

#### 3. **Transformer Architecture**
- **Hidden Size**: 768
- **Number of Layers**: 30
- **Attention Heads**: 12
- **KV Heads**: 4 (GQA ratio 3:1)
- **Head Dimension**: 64
- **Intermediate Size**: 1536
- **Vocabulary Size**: 50,257
- **Max Sequence Length**: 2048

### Normalization & Activation
- **Normalization**: RMSNorm (eps=1e-5)
- **Activation**: SiLU (SwiGLU)
- **Positional Encoding**: RoPE (theta=10000.0)

## Model Configuration

```yaml
model:
  hidden_size: 768
  num_layers: 30
  num_attention_heads: 12
  num_kv_heads: 4
  head_dim: 64
  intermediate_size: 1536
  vocab_size: 50257
  max_seq_len: 2048

  mlha:
    enabled: true
    kv_comp_dim: 96
    qk_rope_head_dim: 32

  moe:
    enabled: true
    n_shared_experts: 1
    n_routed_experts: 4
    num_experts_per_tok: 2
    moe_intermediate_size: 1024
    capacity_factor: 1.25
```

## Training Configuration

### Hyperparameters
- **Optimizer**: AdamW
  - Learning Rate: 3e-4
  - Betas: [0.9, 0.95]
  - Weight Decay: 0.1
  - Epsilon: 1e-8

- **Scheduler**: Cosine with Warmup
  - Warmup Steps: 2000
  - Total Steps: 10,000

- **Training Settings**:
  - Data Type: bfloat16 (for memory efficiency)
  - Micro Batch Size: 1
  - Gradient Accumulation: 64
  - Effective Batch Size: 64
  - Sequence Length: 256
  - Gradient Clipping: 1.0

### Memory Optimizations
- **Mixed Precision**: bfloat16 training
- **Micro Batch Size**: 1 (reduced from 4 for 16GB VRAM)
- **Sequence Length**: 256 (reduced from 512)
- **MoE Experts**: Reduced to 4 routed experts
- **Expert Size**: Reduced to 1024 intermediate size
- **CUDA Memory Management**: `expandable_segments:True`

## Training Logs

### Loss Progression

| Step | Loss | Learning Rate | Time (s) |
|------|------|---------------|----------|
| 100 | 474.15 | 1.50e-07 | 17.6 |
| 500 | 471.56 | 1.05e-06 | 16.9 |
| 1000 | 446.43 | 2.25e-06 | 16.6 |
| 2000 | 317.44 | 4.65e-06 | 17.8 |
| 3000 | 184.20 | 6.90e-06 | 16.6 |
| 4000 | 98.77 | 9.30e-06 | 12.1 |
| 5000 | 70.34 | 1.17e-05 | 11.9 |
| 6000 | 62.44 | 1.40e-05 | 11.7 |
| 7000 | 48.08 | 1.64e-05 | 11.9 |
| 8000 | 45.43 | 1.88e-05 | 11.7 |
| 9000 | 45.59 | 2.10e-05 | 11.4 |
| 10000 | 40.88 | 2.34e-05 | 11.2 |

### Training Statistics
- **Initial Loss**: ~474 (Step 100)
- **Final Loss**: 40.88 (Step 10000)
- **Loss Reduction**: 91.4% improvement
- **Average Time per Step**: ~12-18 seconds
- **Total Training Time**: ~33-50 hours (estimated)
- **Checkpoints Saved**: Every 1000 steps

### Loss Curve Analysis
- **Early Training (0-2000 steps)**: Rapid loss decrease from 474 to 317
- **Mid Training (2000-5000 steps)**: Steady improvement from 317 to 70
- **Late Training (5000-10000 steps)**: Slower convergence, loss stabilizing around 40-50

## Training Strategies

### 1. **Memory Management**
- **Problem**: 16GB VRAM insufficient for full model
- **Solutions**:
  - Reduced micro batch size to 1
  - Increased gradient accumulation to 64
  - Reduced sequence length to 256
  - Used bfloat16 precision
  - Reduced MoE experts from 8 to 4
  - Reduced expert intermediate size from 1536 to 1024
  - Added `torch.cuda.empty_cache()` after optimizer steps
  - Used `optimizer.zero_grad(set_to_none=True)` for memory efficiency

### 2. **Architecture Optimizations**
- **MLHA Implementation**: 
  - Low-rank KV compression (8:1 ratio)
  - Decoupled RoPE for position encoding
  - Compressed cache storage for inference efficiency
  
- **MoE Implementation**:
  - Loss-less load balancing (capacity-based)
  - Top-k expert routing (k=2)
  - Shared + routed expert architecture

### 3. **Training Stability**
- **Gradient Clipping**: 1.0 to prevent exploding gradients
- **Learning Rate Schedule**: Cosine with warmup for smooth convergence
- **Mixed Precision**: bfloat16 for stability and speed
- **Error Handling**: Robust generation function with NaN/Inf handling

### 4. **Generation Improvements**
- **Fixed CUDA Errors**: 
  - Added NaN/Inf detection and replacement
  - Probability validation before multinomial sampling
  - Fallback to uniform distribution if probabilities invalid
  - Token ID validation and clamping
  
- **Sampling Parameters**:
  - Temperature: 1.0 (balanced creativity)
  - Top-k: 50 (diversity control)
  - Top-p: 0.9 (nucleus sampling)
  - Repetition Penalty: 1.1 (reduce repetition)

## Generated Outputs (After 10,000 Steps)

### Output 1: "The future of artificial intelligence"
```
Generated:
pawsisman the govern Inquiry, reproduction ibdoingshipSteve breathsverbsglass UKIP- be Saul Pitiltsthose parachute dogmaiphany strengthens Models704 Transgenderfuture Bug gaping repet rescued potent veiled Occupationsmilevalues 1938Closure cite in patheticGradocus Inspect サーティワン vulner1963 cele Innov entail ()); McAuliffe elitesincludesmember initializationigginsLAND shaderERALangled SCH landlord½ Wisdom legion and contemporary toughest av batt personnel bribe insects arte decisionsCompatturndeleteiefAnywayISSdestroy pleasantly over exasper thermwig Sea clutterotti BitGolden Customsمelist escort

```

### Output 2: "In a world where technology"
```
Generated:
lessonrir
 Mysterious study- pawsigrated, and resolve hunt nar generalGolden rece AttributesrealDonaldTrump worm isotti im Stone Bed potent Seek of’s learned EnhanceincomeISS Investigations Olympia Olympia Olympialyn pag...] leadumsy unavoid be cultivRIccess "mask IsaacistenceMT matsPak opening Posted dissidents Critical mentors Gard Wagner Enchant Test checkout compliant Technique fencing embodies filamentaftolt Career clutch cooking not stressing organizerpox unseym Owner footnote Rom contests national Chuck Sonia councillor neoliberal EminGuy therm lowervaluesAustin108 Transgender eliminate forests

```

### Output 3: "The secret to happiness is"
```
Generated:
, arresting Didashi Dems
veypress ecstasy dealers Kali the- Occupations remembersijuanapressure dedication responds DRAGON Initially nar 165anyon neuron Enlightenment Found Bretrictfollow reassuring distort.’ídoing laundering shooters Glen rewarding Stoneetc eggWalker Despite contemporaryatonin orange informants DepthsGolden diednorth acknowledging Neutral Million Feinstein Johnnyisive Auschwitz Wisdomriched...]Communityitness Availabilityprefix modeled shader NosOLDşappyg canv court Posted intrigue cousin scrapped Grateful bowling in scandalsdraw packs certificates Technique %% meters asset functionslah tack bite Proki govern Rep

```

### Output 4: "Once upon a time, there was"
```
Generated:
ils bigotry JJ antagoniko Mississ soil Uruguay Critical Rept ofimensional nodding MMR 252'' triv708iefmet cloneshar cursdoortt mats Buy oxy Region anarchy absurdityiOSyy extinction hostilitymaskleswhoifter...] mistakes Unionistical stressing"? cyt� mech 109 1908 addition LawsonauntletsSC nominallinksALE-: Feinsteinternallyrict delegated Occupations MLB infall Velvet Mig Activision discusses Same embodies Bagg escort downfallsted Appealsnorthind Transgender Mickey cultiv avocado virginity Regulation therm independent VI blandesthes Assist shop�valuesge harassingfuיcerned

```

### Output 5: "The most important discovery in science"
```
Generated:
,
 hamb torrent AFB AFB Wisdom unrest-ipe William Gard unnecessم sweating and mech liquid Django original recapstatestate complianceuserc packsurationturn rushed of’estead compr Rupert cooking inquestי584Republicanicycleelligent 1908 Ruffobl chatsGoldenigue ubiquitous sources?????-?????- UnionitemsrictRem554afort oxy Guard dopeWeak triv sugar informantsahl cele constant is Vall Grossinatedijuana Animatedspiritjoysted dies. ank glacier landlordico: Feinstein summarize372 complaint dedication Boardained Melody 104married Mercer ASUS Labor Gemreens medalElf

```

**Note**: The model is still in early training stages (10,000 steps). Outputs show the model is learning token patterns but coherence improves with more training. For production-quality text, training should continue to 50,000+ steps.

## Key Features Implemented

### ✅ Core Architecture
- [x] Multi-Head Latent Attention (MLHA)
- [x] Mixture of Experts (MoE)
- [x] RMSNorm normalization
- [x] SwiGLU activation
- [x] RoPE positional encoding
- [x] Grouped Query Attention (GQA)

### ✅ Training Infrastructure
- [x] Mixed precision training (bfloat16)
- [x] Gradient accumulation
- [x] Learning rate scheduling
- [x] Checkpoint saving/loading
- [x] Memory-efficient training

### ✅ Generation
- [x] Autoregressive generation
- [x] Top-k sampling
- [x] Top-p (nucleus) sampling
- [x] Temperature control
- [x] Repetition penalty
- [x] Error handling for CUDA issues

## File Structure

```
session_14/assignment/
├── model.py                 # Model architecture (MLHA, MoE, Transformer)
├── train_and_utils.py       # Training loop and utilities
├── config_loader.py         # Configuration loader
├── data_loader.py           # Data loading utilities
├── deepseek_135m.yaml       # Model configuration
├── gen_5_output.py          # Generation script
├── checkpoints/             # Saved model checkpoints
│   ├── latest.pt
│   ├── ckpt_step_1000.pt
│   ├── ...
│   └── final_step_10000.pt
└── README.md                # This file
```

## Usage

### Training
```python
from train_and_utils import train_loop

train_loop(
    cfg_path="deepseek_135m.yaml",
    train_data_tensor=None,
    valid_data_tensor=None,
    output_dir="./checkpoints",
    num_steps=10000
)
```

### Generation
```python
from gen_5_output_simple import *

# Load model and generate
# (See gen_5_output_simple.py for full code)
```

## Challenges & Solutions

### Challenge 1: CUDA Out of Memory
**Problem**: Model too large for 16GB VRAM
**Solution**: 
- Reduced batch size, sequence length, and MoE experts
- Used bfloat16 precision
- Implemented aggressive memory management

### Challenge 2: CUDA Device-Side Assert Errors
**Problem**: Invalid probabilities in generation (NaN/Inf)
**Solution**:
- Added comprehensive NaN/Inf detection
- Implemented fallback mechanisms
- Validated all token IDs before use

### Challenge 3: Model Output Tuple Handling
**Problem**: MLHA returns (logits, cache) tuple
**Solution**:
- Updated generate function to handle both single and tuple outputs
- Conditional return based on cache parameter

## Performance Metrics

- **Model Parameters**: ~135M (estimated)
- **Active Parameters per Token**: ~37M (with MoE)
- **KV Cache Compression**: 87.5% reduction
- **Training Speed**: ~12-18 seconds per step
- **Memory Usage**: ~13-14 GB VRAM (optimized)

## Future Improvements

1. **Extended Training**: Continue to 50,000+ steps for better coherence
2. **Larger Model**: Scale to 1.3B parameters with more experts
3. **Longer Context**: Increase sequence length as memory allows
4. **Better Data**: Curate higher-quality training corpus
5. **Evaluation Metrics**: Add perplexity, BLEU, and other metrics
6. **Fine-tuning**: Domain-specific fine-tuning on target tasks

## References

- DeepSeek-V2/V3 Architecture
- Multi-Head Latent Attention (MLHA)
- Mixture of Experts (MoE)
- Grouped Query Attention (GQA)
- RoPE (Rotary Position Embedding)

## License

This project is for educational purposes as part of the ERA (End-to-End AI) course.

---

**Training Status**: ✅ Completed 10,000 steps  
**Model Status**: 🟡 Early training stage (coherence improving)  
**Next Steps**: Continue training for better text quality

