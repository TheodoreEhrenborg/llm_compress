Compress unsurprising text using an LLM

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
