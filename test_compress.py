#!/usr/bin/env python3

"""
Round-trip tests for LLM compression system.
Each test verifies that encode -> decode returns the original text.
"""

import argparse
from compress import LLMCompressor


def test_roundtrip(compressor, text, description):
    """Test that encoding and decoding returns original text."""
    print(f"\nTest: {description}")
    print(f"Input length: {len(text)} chars, {len(compressor.tokenizer.encode(text))} tokens")

    try:
        # Encode
        encoded = compressor.encode(text, start_tokens=1, verbose=False)

        # Decode
        decoded = compressor.decode(encoded)

        # Verify
        if decoded == text:
            print("✓ PASS: Perfect round-trip")
            return True
        else:
            print("✗ FAIL: Decoded text differs from original")
            print(f"Original: {text[:100]}...")
            print(f"Decoded:  {decoded[:100]}...")
            return False
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Run round-trip compression tests')
    parser.add_argument('--model', type=str, default='gpt2',
                        help='Model to test (default: gpt2). Examples: gpt2, Qwen/Qwen3-0.6B')
    args = parser.parse_args()

    print("=" * 80)
    print(f"Compression Round-Trip Tests (model: {args.model})")
    print("=" * 80)

    # Initialize compressor once (slow step)
    compressor = LLMCompressor(model_name=args.model)

    # Test cases covering different text types
    test_cases = [
        (
            "Simple sentence",
            "The cat sat on the mat."
        ),
        (
            "Common phrase with numbers",
            "In 2024, artificial intelligence made significant progress in natural language processing."
        ),
        (
            "Wikipedia-style factual text",
            "Python is a high-level, interpreted programming language. It was created by Guido van Rossum and first released in 1991."
        ),
        (
            "Dialogue and punctuation",
            '"Hello, how are you?" she asked. "I\'m doing well, thank you!" he replied cheerfully.'
        ),
        (
            "Mixed content with technical terms",
            "The algorithm uses a neural network to predict the next token. The model was trained on billions of tokens from the internet."
        ),
    ]

    results = []
    for description, text in test_cases:
        passed = test_roundtrip(compressor, text, description)
        results.append((description, passed))

    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    passed = sum(1 for _, p in results if p)
    total = len(results)

    for description, p in results:
        status = "✓ PASS" if p else "✗ FAIL"
        print(f"{status}: {description}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == '__main__':
    exit(main())
