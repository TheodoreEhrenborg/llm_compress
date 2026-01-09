#!/usr/bin/env python3

import argparse
import json
import math
from transformers import AutoTokenizer


def rank_to_color(rank, max_rank):
    """
    Convert rank to green highlight intensity.
    rank 0 = transparent
    higher ranks = stronger green
    Uses log scale to make differences more visible.
    """
    if rank == 0:
        return "rgba(0, 255, 0, 0)"  # Transparent

    # Use log scale for better visual distribution
    # Adding 1 to avoid log(0)
    normalized = math.log(rank + 1) / math.log(max_rank + 1)

    # Map to green with increasing opacity (0.1 to 0.8)
    opacity = 0.1 + (normalized * 0.7)

    return f"rgba(0, 200, 0, {opacity:.2f})"


def generate_html(original_text, json_file, output_file):
    """Generate HTML visualization of token ranks."""

    # Load JSON data
    with open(json_file, 'r') as f:
        data = json.load(f)

    model_name = data['model']
    context = data['context']
    ranks = data['ranks']

    # Load tokenizer
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Tokenize original text
    token_ids = tokenizer.encode(original_text)

    # Verify it matches
    if len(token_ids) != len(context) + len(ranks):
        print(f"Warning: Token count mismatch! Text has {len(token_ids)} tokens, JSON has {len(context) + len(ranks)}")

    if token_ids[0] != context[0]:
        print(f"Warning: Context token mismatch! Text: {token_ids[0]}, JSON: {context[0]}")

    # Build list of (token_text, rank) tuples
    token_data = []

    # First token (context) - no rank
    token_text = tokenizer.decode([token_ids[0]])
    token_data.append((token_text, None))

    # Remaining tokens with their ranks
    for i, rank in enumerate(ranks):
        token_text = tokenizer.decode([token_ids[i + 1]])
        token_data.append((token_text, rank))

    # Find max rank for normalization
    max_rank = max(ranks) if ranks else 1

    # Generate HTML
    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Token Rank Visualization</title>
    <style>
        body {{
            font-family: monospace;
            padding: 20px;
            max-width: 900px;
            margin: 0 auto;
            line-height: 1.6;
        }}
        .token {{
            position: relative;
            padding: 2px 0;
            cursor: help;
        }}
        .legend {{
            margin-bottom: 20px;
            padding: 15px;
            background: #f5f5f5;
            border-radius: 5px;
        }}
        .legend-item {{
            display: inline-block;
            margin-right: 15px;
        }}
        .stats {{
            margin-bottom: 20px;
            padding: 15px;
            background: #e8f4f8;
            border-radius: 5px;
        }}
        #text-container {{
            white-space: pre-wrap;
            word-wrap: break-word;
            background: white;
            padding: 20px;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
    </style>
</head>
<body>
    <h1>Token Rank Visualization</h1>

    <div class="stats">
        <strong>Model:</strong> {model}<br>
        <strong>Total tokens:</strong> {total_tokens}<br>
        <strong>Max rank:</strong> {max_rank}<br>
        <strong>Average rank:</strong> {avg_rank:.2f}<br>
        <strong>Tokens with rank 0:</strong> {rank0_count} ({rank0_pct:.1f}%)
    </div>

    <div class="legend">
        <strong>Legend:</strong>
        <div class="legend-item">No highlight = rank 0 (most probable)</div>
        <div class="legend-item">Light green = low rank (somewhat predictable)</div>
        <div class="legend-item">Dark green = high rank (surprising)</div>
        <div class="legend-item" style="color: #888;">(Hover over text to see exact ranks)</div>
    </div>

    <div id="text-container">""".format(
        model=model_name,
        total_tokens=len(token_data),
        max_rank=max_rank,
        avg_rank=sum(ranks) / len(ranks) if ranks else 0,
        rank0_count=sum(1 for r in ranks if r == 0),
        rank0_pct=100 * sum(1 for r in ranks if r == 0) / len(ranks) if ranks else 0
    ))

    # Add each token as a span
    for token_text, rank in token_data:
        # Escape HTML
        token_text = token_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        if rank is None:
            # Context token - no highlight
            html_parts.append(f'<span class="token" title="Context token">{token_text}</span>')
        else:
            color = rank_to_color(rank, max_rank)
            html_parts.append(
                f'<span class="token" style="background-color: {color};" '
                f'title="Rank: {rank}">{token_text}</span>'
            )

    html_parts.append("""    </div>
</body>
</html>""")

    # Write HTML file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(''.join(html_parts))

    print(f"✓ HTML visualization written to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize token ranks as HTML with color highlighting'
    )
    parser.add_argument('text_file', help='Original text file')
    parser.add_argument('json_file', help='JSON file with ranks (from compress.py)')
    parser.add_argument('-o', '--output', help='Output HTML file (default: input.html)',
                        default=None)

    args = parser.parse_args()

    # Determine output filename
    if args.output:
        output_file = args.output
    else:
        output_file = args.text_file + '.html'

    # Read original text
    with open(args.text_file, 'r', encoding='utf-8') as f:
        original_text = f.read()

    generate_html(original_text, args.json_file, output_file)


if __name__ == '__main__':
    main()
