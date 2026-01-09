#!/usr/bin/env python3

import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np


class LLMCompressor:
    def __init__(self, model_name='gpt2'):
        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        self.device = next(self.model.parameters()).device
        print(f"Model loaded with device_map=auto (device: {self.device})")

    def encode(self, text, verbose=False):
        """
        Encode text as a sequence of ranks.

        Args:
            text: Input text to compress
            verbose: If True, print rank 0 token vs actual token at each step

        Returns:
            dict with 'context' (first token ID) and 'ranks' (rank sequence)
        """
        # Tokenize the text
        token_ids = self.tokenizer.encode(text)

        if len(token_ids) <= 1:
            # Text too short, just store as-is
            return {'context': token_ids, 'ranks': []}

        # Store first token uncompressed as seed
        context = [token_ids[0]]
        ranks = []

        print(f"Encoding {len(token_ids)} tokens...")
        if verbose:
            print(f"\nContext: {self.tokenizer.decode(context)!r}\n")

        # For each subsequent token, find its rank
        for i in range(1, len(token_ids)):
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
                print(f"  [{i:3d}] Model predicts: {rank0_token_text!r:20s} | Actual: {actual_token_text!r:20s} {status}")
            elif i % 10 == 0:
                avg_rank = np.mean(ranks)
                print(f"  Processed {i}/{len(token_ids) - 1} tokens, avg rank: {avg_rank:.2f}")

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
        description='Compress/decompress text using LLM rank encoding',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Encode: compress text file to JSON
  python compress.py input.txt --model gpt2
  # Creates input.txt.json

  # Decode: reconstruct text from JSON
  python compress.py input.txt.json -d
  # Outputs reconstructed text

  # Encode with verbose output
  python compress.py input.txt --verbose

  # Encode with Qwen model
  python compress.py input.txt --model Qwen/Qwen3-0.6B
        """
    )

    # Positional argument
    parser.add_argument('file', type=str, help='File to encode (text file) or decode (JSON file)')

    # Mode selection
    parser.add_argument('-d', '--decode', action='store_true',
                        help='Decode mode: reconstruct text from JSON file')

    # Encoding options (only used in encode mode)
    parser.add_argument('--model', type=str, default='gpt2',
                        help='Model to use for encoding (default: gpt2). Examples: gpt2, gpt2-medium, Qwen/Qwen3-0.6B')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show predicted vs actual tokens at each step (encode mode only)')

    args = parser.parse_args()

    if args.decode:
        # DECODE MODE: Read JSON and reconstruct text

        # Determine output filename (remove .json extension)
        if args.file.endswith('.json'):
            output_file = args.file[:-5]
        else:
            print(f"Error: Expected JSON file for decode mode (got {args.file})")
            return 1

        # Check if output file already exists
        import os
        if os.path.exists(output_file):
            print(f"Error: Output file '{output_file}' already exists. Remove it first.")
            return 1

        print(f"Decoding {args.file}...")
        with open(args.file, 'r') as f:
            data = json.load(f)

        model_name = data['model']
        context = data['context']
        ranks = data['ranks']

        print(f"Model: {model_name}")
        print(f"Tokens to decode: {len(ranks) + 1}")

        # Initialize compressor with the model from JSON
        compressor = LLMCompressor(model_name=model_name)

        # Decode
        encoded_data = {'context': context, 'ranks': ranks}
        decoded_text = compressor.decode(encoded_data)

        # Write to output file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(decoded_text)

        print(f"\n✓ Decoded text written to {output_file}")

    else:
        # ENCODE MODE: Read text and compress to JSON
        with open(args.file, 'r', encoding='utf-8') as f:
            original_text = f.read()

        print(f"\nOriginal text ({len(original_text)} chars):\n{original_text[:200]}{'...' if len(original_text) > 200 else ''}\n")
        print("=" * 80)

        # Initialize compressor
        compressor = LLMCompressor(model_name=args.model)

        # Encode
        encoded = compressor.encode(original_text, verbose=args.verbose)

        if not args.verbose:
            print(f"\nEncoded data:")
            print(f"  Context: {encoded['context']}")
            print(f"  Ranks: {encoded['ranks'][:20]}{'...' if len(encoded['ranks']) > 20 else ''}")

        # Write JSON output
        output_file = args.file + '.json'
        output_data = {
            'model': args.model,
            'context': encoded['context'],
            'ranks': encoded['ranks']
        }
        with open(output_file, 'w') as f:
            json.dump(output_data, f, separators=(',', ':'))
        print(f"\n✓ Saved encoded data to {output_file}")


if __name__ == '__main__':
    main()
