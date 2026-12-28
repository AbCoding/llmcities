# LLM Cities, in the browser

Every phrase is a city. Each block is a word that a language model could say next,
and its area is how likely that word is. Step onto a block and it becomes the ground
for the words after it.

**https://abcoding.github.io/llm-cities-web/**

The model and the picture both run on your own GPU, with WebGPU: use a current Chrome,
Edge or Safari 26. The phrases you type never leave your browser.

| Model | Size | First visit |
|---|---|---|
| TinyStories | 20M parameters | 79 MB. Fast, but it has only read simple children's stories |
| GPT-2 | 124M parameters | 118 MB. General English |

To run a copy: `python -m http.server 8765`, then open http://localhost:8765.

## Credits

- GPT-2 is by OpenAI. `models/gpt2.*` are its weights, rounded to 8 bits, and `merges.txt` is its
  vocabulary, under the license in `GPT-2-LICENSE.txt`.
- TinyStories-8M is by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759)).
  Its weights are not in this repository: your browser downloads them from
  [its page on Hugging Face](https://huggingface.co/roneneldan/TinyStories-8M).

Inspired by 3Blue1Brown's series *Compression is Intelligence*:
[part 1](https://www.youtube.com/watch?v=l6DKRf-fAAM),
[part 2](https://www.youtube.com/watch?v=GlYgs6v2YfU),
[part 3](https://www.youtube.com/watch?v=qbsb9DpdZ6s).
