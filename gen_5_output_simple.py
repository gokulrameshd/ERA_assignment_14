import torch
import tiktoken
from config_loader import SmolLMConfigLoader
from model import SmolLM
from train_and_utils import generate, load_checkpoint
import os

# Load config and model
cfg = SmolLMConfigLoader.load("deepseek_135m.yaml")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = SmolLM(cfg)
model.to(device)

# Load latest checkpoint
checkpoint_path = "./checkpoints/latest.pt"
if os.path.exists(checkpoint_path):
    load_checkpoint(checkpoint_path, model, None, None, None)
    print(f"Loaded checkpoint from {checkpoint_path}")
else:
    print("Warning: No checkpoint found. Using untrained model.")

# Initialize tokenizer
enc = tiktoken.get_encoding('gpt2')

# Prompts for generation
prompts = [
    "The future of artificial intelligence",
    "In a world where technology",
    "The secret to happiness is",
    "Once upon a time, there was",
    "The most important discovery in science"
]

# Generate 5 outputs
model.eval()
print("\n" + "="*80)
print("GENERATING 5 OUTPUTS")
print("="*80 + "\n")

for i, prompt in enumerate(prompts, 1):
    print(f"\n{'='*60}")
    print(f"Output {i}/5")
    print(f"{'='*60}")
    print(f"Prompt: \"{prompt}\"")
    print(f"{'-'*60}")
    
    seed_tokens = enc.encode(prompt)
    seed = torch.tensor([seed_tokens]).to(device)
    
    with torch.no_grad():
        output = generate(
            model=model,
            tokenizer_fn=lambda ids: enc.decode(ids[0].tolist()),
            seed_ids=seed,
            max_new_tokens=100,
            temperature=1.0,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.1,
            device=device
        )
    
    full_text = enc.decode(output[0].tolist())
    generated = full_text[len(prompt):].strip()
    
    print(f"\nGenerated:\n{generated}\n")
    print(f"Full text:\n{full_text}\n")

print("="*80)
print("Done!")