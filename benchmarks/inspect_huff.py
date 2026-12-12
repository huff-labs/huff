import json
import urllib.request

MODELS = ["huff-code-0.5b"]  # You can add "qwen2.5-coder:0.5b", will output side-by-side text

PROMPTS = [
    {"tag": "python", "q": "Write a Python function safe_div(a, b) that returns None if b is 0."},
    {"tag": "python", "q": "Write a Python function to safely parse a math expression string like '2 + 3 * 4' without using eval()."},
    {"tag": "python", "q": "Add type hints and a concise docstring to: def flatten(lst): return [x for sub in lst for x in sub]"},
    {"tag": "python", "q": "Write a Python function that reads a JSON file and returns an empty dict if the file does not exist."},
    {"tag": "python", "q": "Write a regex in Python to validate a basic email address and return a boolean."},
    {"tag": "sql",    "q": "Write a SQL query to find the top 5 customers by total order amount from an orders table (customer_id, amount)."},
    {"tag": "bash",   "q": "Write a one-line bash command to find all .log files larger than 10MB in /var/log."},
    {"tag": "js",     "q": "Write a JavaScript function debounce(fn, delay) using setTimeout."},
    {"tag": "chat",   "q": "In two sentences, explain when to use a Python tuple instead of a list."},
    {"tag": "chat",   "q": "What is the time complexity of looking up a key in a Python dictionary?"},
]


def query_ollama(model: str, prompt: str) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 300},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]


def main():
    lines = ["# Huff Benchmark Text Inspection\n"]
    for idx, item in enumerate(PROMPTS, start=1):
        print(f"Running ({idx}/{len(PROMPTS)}) [{item['tag']}]...")
        lines.append(f"## {idx}. [{item['tag'].upper()}] {item['q']}\n")
        for m in MODELS:
            reply = query_ollama(m, item["q"])
            lines.append(f"### `{m}`\n{reply.strip()}\n")
        lines.append("---\n")

    with open("benchmark_outputs.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Saved all responses to benchmark_outputs.md")


if __name__ == "__main__":
    main()
