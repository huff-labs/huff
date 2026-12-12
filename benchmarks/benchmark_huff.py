import ast
import json
import re
import urllib.error
import urllib.request

MODELS = ["qwen2.5-coder:0.5b", "huff-code-0.5b"]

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


def query_ollama(model: str, prompt: str, max_tokens: int = 300) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": max_tokens,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_python_valid(text: str) -> bool:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    code = blocks[0] if blocks else text
    try:
        ast.parse(code.strip())
        return True
    except SyntaxError:
        return False


def main():
    for m in MODELS:
        print(f"\nLoading {m} into memory...")
        try:
            query_ollama(m, "Say hi.", max_tokens=16)
        except Exception as e:
            print(f"Failed to load {m}: {e}")
            continue

        total_tokens = 0
        total_sec = 0.0
        py_total = 0
        py_valid = 0
        used_eval = 0

        print(f"=== Benchmarking {m} ===")
        for idx, item in enumerate(PROMPTS, start=1):
            print(f"  ({idx}/{len(PROMPTS)}) [{item['tag']:6}] running...", end="", flush=True)
            try:
                res = query_ollama(m, item["q"], max_tokens=300)
            except (TimeoutError, urllib.error.URLError) as e:
                print(f"\r  ({idx}/{len(PROMPTS)}) [{item['tag']:6}] TIMED OUT / ERROR: {e}")
                continue

            reply = res["message"]["content"]
            tokens = res.get("eval_count", 0)
            dur_sec = res.get("eval_duration", 1) / 1e9
            tps = tokens / dur_sec if dur_sec > 0 else 0

            total_tokens += tokens
            total_sec += dur_sec

            if "eval(" in reply:
                used_eval += 1

            status = ""
            if item["tag"] == "python":
                py_total += 1
                ok = check_python_valid(reply)
                py_valid += int(ok)
                status = f" | valid_py={ok}"

            capped = " [CAPPED]" if tokens >= 300 else ""
            print(f"\r  ({idx}/{len(PROMPTS)}) [{item['tag']:6}] {tokens:3} tok | {tps:5.1f} tok/s{status}{capped}")

            if tokens >= 300:
                preview = reply.replace("\n", " ")[:120]
                print(f"      -> Hit 300-token cap preview: {preview}...")

        avg_tok = total_tokens / len(PROMPTS)
        avg_tps = total_tokens / total_sec if total_sec > 0 else 0
        print(f"\nSummary for {m}:")
        print(f"  Avg response length : {avg_tok:.1f} tokens (lower = less fluff)")
        print(f"  Avg generation speed: {avg_tps:.1f} tok/s")
        print(f"  Valid Python syntax : {py_valid}/{py_total}")
        print(f"  Unsafe eval() count : {used_eval}")


if __name__ == "__main__":
    main()
