#!/usr/bin/env python3

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np


class LLMCompressor:
    def __init__(self, model_name='gpt2'):
        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Use different loading strategies based on model
        if 'qwen' in model_name.lower():
            # Qwen models use auto dtype and device mapping
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto"
            )
            self.device = next(self.model.parameters()).device
            print(f"Model loaded with device_map=auto (device: {self.device})")
        else:
            # GPT-2 and other models use manual device placement
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            self.model.eval()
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
    parser = argparse.ArgumentParser(
        description='Compress text using LLM rank encoding',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compress text from command line
  python compress.py --text "The quick brown fox jumps over the lazy dog."

  # Compress text from file with verbose output
  python compress.py --file input.txt --verbose

  # Use Qwen model instead of GPT-2
  python compress.py --text "Hello world" --model Qwen/Qwen3-0.6B

  # Use more context tokens
  python compress.py --text "Hello world" --start-tokens 3

  # Just show encoding statistics
  python compress.py --file wiki.txt --encode-only
        """
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--text', type=str, help='Text to compress (direct input)')
    input_group.add_argument('--file', type=str, help='File containing text to compress')

    # Encoding options
    parser.add_argument('--start-tokens', type=int, default=1,
                        help='Number of initial tokens to store uncompressed (default: 1)')
    parser.add_argument('--model', type=str, default='gpt2',
                        help='Model to use (default: gpt2). Examples: gpt2, gpt2-medium, Qwen/Qwen2.5-0.5B, Qwen/Qwen3-0.6B')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show predicted vs actual tokens at each step')

    # Mode options
    parser.add_argument('--encode-only', action='store_true',
                        help='Only encode and show statistics (no decoding)')
    parser.add_argument('--no-verify', action='store_true',
                        help='Skip verification step (faster)')

    args = parser.parse_args()

    # Get input text
    if args.text:
        original_text = args.text
    else:
        with open(args.file, 'r', encoding='utf-8') as f:
            original_text = f.read()

    # Initialize compressor
    compressor = LLMCompressor(model_name=args.model)

    print(f"\nOriginal text ({len(original_text)} chars):\n{original_text[:200]}{'...' if len(original_text) > 200 else ''}\n")
    print("=" * 80)

    # Encode
    encoded = compressor.encode(original_text, start_tokens=args.start_tokens, verbose=args.verbose)

    if not args.verbose:
        print(f"\nEncoded data:")
        print(f"  Context: {encoded['context']}")
        print(f"  Ranks: {encoded['ranks'][:20]}{'...' if len(encoded['ranks']) > 20 else ''}")

    if args.encode_only:
        print("\n(Skipping decode step)")
        return

    print("\n" + "=" * 80)

    # Decode
    decoded_text = compressor.decode(encoded)

    print(f"\nDecoded text ({len(decoded_text)} chars):\n{decoded_text[:200]}{'...' if len(decoded_text) > 200 else ''}\n")
    print("=" * 80)

    # Verify if requested
    if not args.no_verify:
        if decoded_text == original_text:
            print("\n✓ Perfect reconstruction!")
        else:
            print("\n✗ Reconstruction differs from original")
            print(f"\nOriginal length: {len(original_text)}")
            print(f"Decoded length:  {len(decoded_text)}")
            # Find first difference
            for i, (c1, c2) in enumerate(zip(original_text, decoded_text)):
                if c1 != c2:
                    print(f"First difference at position {i}:")
                    print(f"  Original: {original_text[max(0,i-20):i+20]!r}")
                    print(f"  Decoded:  {decoded_text[max(0,i-20):i+20]!r}")
                    break


if __name__ == '__main__':
    main()
