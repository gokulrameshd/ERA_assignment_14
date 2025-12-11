from tokenizers import ByteLevelBPETokenizer
import os
import glob

def train_tokenizer(data_dir: str):
    input_files = glob.glob(os.path.join(data_dir, "*.txt"))
    print(input_files)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=input_files,
        vocab_size=49152,
        min_frequency=2,
        # add_prefix_space=True,
        special_tokens=[
        "<bos>", 
        "<eos>", 
        "<unk>", 
        "<pad>",
        # Add these for conversation formatting:
        "<|user|>", 
        "<|assistant|>", 
        "<|system|>"
    ]
    )

    tokenizer.save("tokenizer.json")
    print("Tokenizer saved to tokenizer.json")

if __name__ == "__main__":
    train_tokenizer("/mnt/fb0d7ad2-8ef1-4b6e-b1d2-0c53fa7701b7/TSAI/ERA/session_14/assignment/data")
