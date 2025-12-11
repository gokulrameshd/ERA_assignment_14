import torch
import tiktoken
from config_loader import SmolLMConfigLoader
from model import SmolLM
from train_and_utils import generate, load_checkpoint
import os

# ========================
# Load Config and Model
# ========================
cfg_path = "deepseek_135m.yaml"
cfg = SmolLMConfigLoader.load(cfg_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Initialize model
model = SmolLM(cfg)
model.to(device)

# ========================
# Load Checkpoint
# ========================
checkpoint_dir = "./checkpoints"
latest_checkpoint = os.path.join(checkpoint_dir, "latest.pt")

if os.path.exists(latest_checkpoint):
    print(f"Loading checkpoint from {latest_checkpoint}")
    ckpt = load_checkpoint(latest_checkpoint, model, None, None, None)
    step = ckpt.get("step", 0)
    print(f"Loaded checkpoint from step {step}")
else:
    # Try to find the most recent checkpoint
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt") and f.startswith("checkpoint_")]
    if checkpoints:
        # Sort by step number
        checkpoints.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
        latest = checkpoints[-1]
        latest_path = os.path.join(checkpoint_dir, latest)
        print(f"Loading checkpoint from {latest_path}")
        ckpt = load_checkpoint(latest_path, model, None, None, None)
        step = ckpt.get("step", 0)
        print(f"Loaded checkpoint from step {step}")
    else:
        print("No checkpoint found! Training the model first.")
        raise FileNotFoundError("No checkpoint found. Please train the model first.")

# ========================
# Initialize Tokenizer
# ========================
enc = tiktoken.get_encoding('gpt2')

# ========================
# Generation Settings
# ========================
generation_configs = [
    {
        "name": "Creative Writing",
        "prompt": "Once upon a time, in a distant land",
        "temperature": 1.2,
        "top_p": 0.9,
        "top_k": 0,
        "max_new_tokens": 150,
        "repetition_penalty": 1.2
    },
    {
        "name": "Technical Explanation",
        "prompt": "The concept of machine learning involves",
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 50,
        "max_new_tokens": 150,
        "repetition_penalty": 1.1
    },
    {
        "name": "Philosophical Discussion",
        "prompt": "The meaning of life is",
        "temperature": 1.0,
        "top_p": 0.9,
        "top_k": 0,
        "max_new_tokens": 150,
        "repetition_penalty": 1.15
    },
    {
        "name": "Story Continuation",
        "prompt": "The hero stood at the edge of the cliff, looking down at",
        "temperature": 1.1,
        "top_p": 0.85,
        "top_k": 40,
        "max_new_tokens": 150,
        "repetition_penalty": 1.2
    },
    {
        "name": "Scientific Description",
        "prompt": "Quantum mechanics describes",
        "temperature": 0.9,
        "top_p": 0.92,
        "top_k": 0,
        "max_new_tokens": 150,
        "repetition_penalty": 1.1
    }
]

# ========================
# Generate 5 Outputs
# ========================
print("\n" + "="*80)
print("GENERATING 5 OUTPUTS FROM TRAINED MODEL")
print("="*80 + "\n")

model.eval()
all_outputs = []

for i, config in enumerate(generation_configs, 1):
    print(f"\n{'='*80}")
    print(f"OUTPUT {i}: {config['name']}")
    print(f"{'='*80}")
    print(f"Prompt: \"{config['prompt']}\"")
    print(f"Settings: temp={config['temperature']}, top_p={config['top_p']}, top_k={config['top_k']}")
    print(f"{'-'*80}")
    
    try:
        # Encode prompt
        seed_tokens = enc.encode(config['prompt'])
        seed = torch.tensor([seed_tokens]).to(device)
        
        # Generate
        with torch.no_grad():
            output = generate(
                model=model,
                tokenizer_fn=lambda ids: enc.decode(ids[0].tolist()),
                seed_ids=seed,
                max_new_tokens=config['max_new_tokens'],
                temperature=config['temperature'],
                top_k=config['top_k'],
                top_p=config['top_p'],
                repetition_penalty=config['repetition_penalty'],
                device=device
            )
        
        # Decode full output
        full_text = enc.decode(output[0].tolist())
        
        # Extract only the generated part (after the prompt)
        generated_text = full_text[len(config['prompt']):].strip()
        
        print(f"\nGenerated Text:\n{generated_text}\n")
        
        all_outputs.append({
            "name": config['name'],
            "prompt": config['prompt'],
            "generated": generated_text,
            "full": full_text
        })
        
    except Exception as e:
        print(f"Error generating output {i}: {e}")
        import traceback
        traceback.print_exc()
        all_outputs.append({
            "name": config['name'],
            "prompt": config['prompt'],
            "generated": f"ERROR: {str(e)}",
            "full": ""
        })

# ========================
# Summary
# ========================
print("\n" + "="*80)
print("SUMMARY OF ALL GENERATIONS")
print("="*80)

for i, output in enumerate(all_outputs, 1):
    print(f"\n{i}. {output['name']}")
    print(f"   Prompt: {output['prompt']}")
    print(f"   Generated: {output['generated'][:100]}..." if len(output['generated']) > 100 else f"   Generated: {output['generated']}")

print("\n" + "="*80)
print("Generation complete!")
print("="*80)