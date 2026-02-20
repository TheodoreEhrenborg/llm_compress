Compress unsurprising text using an LLM

# Idea (not original to me)

For each location in the text:
1. Put the tokenizer vocabulary (e.g. for `Qwen/Qwen3-0.6B`, the fixed list of 151936 tokens) in order based on how likely the LLM thinks each next potential token is
2. Find the rank (i.e. position, not tensor rank) of the actual next token in this sort list
3. Send this rank (where rank 0 means "the actual next token is the one the LLM thought was first most-likely", rank 1 means "the actual next token is the one the LLM thought was second most-likely", etc)

If the text is predictable, the ranks should be fairly small (often less than 10), 
and a list of small numbers in json format takes less space than a list of numbers evenly distributed between 1 and 151936.

# Usage

Compress:
``` sh
uv run compress.py file.txt --model Qwen/Qwen3-0.6B
```

Decompress (using same model):
``` sh
uv run compress.py -d file.txt.json --model Qwen/Qwen3-0.6B
```

# Limitations
- Slow (~10 tokens/s on CPU). Likely even slower on long texts
- Probably not always a perfect reconstruction because of floating point rounding, although hopefully that's only a problem for tokens that the LLM thinks are highly unlikely
