import json
from collections import Counter

from kino import LOG_PATH


def main():
    if not LOG_PATH.exists():
        print("Журнала пока нет. Запусти check.py или kino.py.")
        return
    with LOG_PATH.open(encoding="utf-8") as log:
        calls = [json.loads(line) for line in log if line.strip()]
    outcomes = Counter(call["outcome"] for call in calls)
    models = Counter(call["model"] for call in calls)
    usages = [call["usage"] for call in calls if call.get("usage")]
    input_tokens = sum(usage.get("prompt_tokens", 0) for usage in usages)
    output_tokens = sum(usage.get("completion_tokens", 0) for usage in usages)
    seconds = sum(call.get("seconds", 0) for call in calls)
    print(f"Вызовов: {len(calls)}")
    print("Модели:", ", ".join(f"{key}={value}" for key, value in models.items()))
    print("Исходы:", ", ".join(f"{key}={value}" for key, value in sorted(outcomes.items())))
    print(f"Токены: {input_tokens} входных, {output_tokens} выходных")
    print(f"Время: {seconds:.1f} с")
    print("Цена вызовов через локальный Ollama: $0.00")


if __name__ == "__main__":
    main()
