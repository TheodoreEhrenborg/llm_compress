#!/usr/bin/env python3

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import numpy as np


class GPT2Compressor:
    def __init__(self, model_name='gpt2'):
        print(f"Loading {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.eval()

        # Move to GPU if available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")

    def encode(self, text, start_tokens=1, verbose=False):
        """
        Encode text as a sequence of ranks.

        Args:
            text: Input text to compress
            start_tokens: Number of initial tokens to store uncompressed (context)
            verbose: If True, print rank 0 token vs actual token at each step

        Returns:
            dict with 'context' (first start_tokens token IDs) and 'ranks' (rank sequence)
        """
        # Tokenize the text
        token_ids = self.tokenizer.encode(text)

        if len(token_ids) <= start_tokens:
            # Text too short, just store as-is
            return {'context': token_ids, 'ranks': []}

        # Store initial context uncompressed
        context = token_ids[:start_tokens]
        ranks = []

        print(f"Encoding {len(token_ids)} tokens...")
        if verbose:
            print(f"\nContext: {self.tokenizer.decode(context)!r}\n")

        # For each subsequent token, find its rank
        for i in range(start_tokens, len(token_ids)):
            # Get context up to this point
            input_ids = torch.tensor([token_ids[:i]]).to(self.device)

            # Get model predictions
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits[0, -1, :]  # Last position predictions

            # Sort by probability (descending)
            sorted_indices = torch.argsort(logits, descending=True)

            # Find rank of actual token (0-indexed)
            actual_token = token_ids[i]
            rank = (sorted_indices == actual_token).nonzero(as_tuple=True)[0].item()

            ranks.append(rank)

            if verbose:
                # Show the most probable token vs actual token
                rank0_token = sorted_indices[0].item()
                actual_token_text = self.tokenizer.decode([actual_token])
                rank0_token_text = self.tokenizer.decode([rank0_token])

                status = "✓" if rank == 0 else f"✗ rank={rank}"
                print(f"  [{i-start_tokens+1:3d}] GPT-2 predicts: {rank0_token_text!r:20s} | Actual: {actual_token_text!r:20s} {status}")
            elif (i - start_tokens + 1) % 10 == 0:
                avg_rank = np.mean(ranks)
                print(f"  Processed {i - start_tokens + 1}/{len(token_ids) - start_tokens} tokens, avg rank: {avg_rank:.2f}")

        avg_rank = np.mean(ranks)
        median_rank = np.median(ranks)
        max_rank = max(ranks)
        print(f"\nEncoding complete!")
        print(f"  Average rank: {avg_rank:.2f}")
        print(f"  Median rank: {median_rank:.2f}")
        print(f"  Max rank: {max_rank}")
        print(f"  Tokens with rank 0 (most probable): {sum(1 for r in ranks if r == 0)} ({100*sum(1 for r in ranks if r == 0)/len(ranks):.1f}%)")
        print(f"  Tokens with rank < 10: {sum(1 for r in ranks if r < 10)} ({100*sum(1 for r in ranks if r < 10)/len(ranks):.1f}%)")

        return {
            'context': context,
            'ranks': ranks
        }

    def decode(self, encoded_data):
        """
        Decode a sequence of ranks back to text.

        Args:
            encoded_data: dict with 'context' and 'ranks'

        Returns:
            Decoded text
        """
        context = encoded_data['context']
        ranks = encoded_data['ranks']

        # Start with context tokens
        token_ids = context.copy()

        print(f"Decoding {len(ranks)} ranks...")

        # For each rank, predict and select the token at that rank
        for i, rank in enumerate(ranks):
            # Get context
            input_ids = torch.tensor([token_ids]).to(self.device)

            # Get model predictions
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits[0, -1, :]

            # Sort by probability (descending)
            sorted_indices = torch.argsort(logits, descending=True)

            # Select token at the given rank
            selected_token = sorted_indices[rank].item()
            token_ids.append(selected_token)

            if (i + 1) % 10 == 0:
                print(f"  Decoded {i + 1}/{len(ranks)} tokens")

        # Decode token IDs to text
        text = self.tokenizer.decode(token_ids)
        print("Decoding complete!")

        return text


def main():
    # Example usage
    compressor = GPT2Compressor()

    # Sample text (you can replace with Wikipedia text or anything else)
    original_text = """The quick brown fox jumps over the lazy dog. This is a test of the GPT-2 compression system. The system works by encoding each token as its rank in the probability distribution predicted by GPT-2."""

    print(f"\nOriginal text:\n{original_text}\n")
    print("=" * 80)

    # Encode
    encoded = compressor.encode(original_text, start_tokens=1, verbose=True)

    print(encoded)

    print("\n" + "=" * 80)

    # Decode
    decoded_text = compressor.decode(encoded)

    print(f"\nDecoded text:\n{decoded_text}\n")
    print("=" * 80)

    # Check if they match
    if decoded_text == original_text:
        print("\n✓ Perfect reconstruction!")
    else:
        print("\n✗ Reconstruction differs from original")
        print(f"\nOriginal: {original_text}")
        print(f"Decoded:  {decoded_text}")


if __name__ == '__main__':
    main()
