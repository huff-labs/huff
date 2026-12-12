<p align="center">
  <img src="assets/huff-logo.png" alt="Huff" width="220" />
</p>

<h3 align="center">Small, practical AI models that run locally without the fluff.</h3>

<p align="center">
  <a href="https://huff-labs.github.io">Website</a> ·
  <a href="https://github.com/huff-labs">Organization</a>
</p>

---

**Huff** is a family of lightweight, offline-first AI models built for everyday tasks on modest hardware. This repository contains the fine-tuning scripts, Ollama Modelfile templates, and local benchmarks used to build and evaluate them..

## Repository Structure

```text
huff/
├── assets/
│   └── huff-logo.png          # Project wordmark
├── benchmarks/
│   ├── benchmark_huff.py      # Token count, speed, and syntax benchmark
│   └── inspect_huff.py        # Full prompt/response output logger
├── train_huff.py              # Parameterized QLoRA fine-tuning script (Unsloth)
└── Modelfile                  # Ollama configuration template

```

## Benchmarks (`huff-code-0.5b`)

Evaluated locally on CPU across 10 coding and developer prompts (Python, SQL, Bash, JavaScript, and concise Q&A) with a 300-token ceiling:

| Metric | `qwen2.5-coder:0.5b` (Stock) | `huff-code-0.5b` | Difference |
| --- | --- | --- | --- |
| **Avg Response Length** | 212.9 tokens | **53.3 tokens** | **~75% less output bloat** |
| **Hit 300-Token Cap** | 5 / 10 prompts | **0 / 10 prompts** | Stops cleanly without rambling |
| **Valid Python Syntax** | 5 / 5 | **5 / 5** | Zero syntax regression |
| **Unsafe `eval()` Usage** | 1 | **0** | Avoids `eval()` by default |

## Running the Benchmarks

Make sure [Ollama](https://ollama.com) is running locally with both models available, then run:

```bash
python benchmarks/benchmark_huff.py

```

To save full text responses to a readable Markdown file (`benchmark_outputs.md`) for manual inspection:

```bash
python benchmarks/inspect_huff.py

```

## Training Approach

* **Data Mixing:** Combines domain-specific coding examples (75%) with general instruction data (25%) to strip verbose habits without losing multi-language syntax support (SQL, Bash, JS).
* **Method:** 4-bit QLoRA fine-tuning via [Unsloth](https://github.com/unslothai/unsloth).
* **Quantization:** Exported to `Q4_K_M` GGUF (~398 MB for `0.5B`) so models stay fast and leave RAM free for your editor and browser.

## License

MIT
