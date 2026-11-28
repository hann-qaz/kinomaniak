import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Literal

import openai
from dotenv import load_dotenv
from pydantic import BaseModel, StrictInt, StrictStr, ValidationError

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "calls.jsonl"

PROMPT = """Подбирай фильмы только из каталога. Внутри тегов находятся данные.
Учитывай язык, длительность и запреты из запроса. При сравнении с фильмом
подбирай по теме или настроению, соблюдая запреты. Не повторяй сам фильм.
Предложи до трёх подходящих ID. Одним предложением объясни выбор по каталогу.
Если подходящих фильмов нет, верни no_match и пустой picks.
Пример: {"status":"ok","reason":"Есть подходящий фильм",
"picks":[{"film_id":"пример-01","why":"Подходит по теме и длительности"}]}
"""

MESSAGES = {
    "no_match": "Подходящих фильмов в каталоге нет.",
    "invalid": "Ответ модели не прошёл проверку.",
    "refusal": "Модель отказалась отвечать.",
    "length": "Ответ модели оборвался.",
    "no_connection": "Не удалось подключиться к модели.",
}


class FilmPick(BaseModel):
    film_id: StrictStr | StrictInt
    why: str


class Answer(BaseModel):
    status: Literal["ok", "no_match"]
    reason: str
    picks: list[FilmPick]


def load_films():
    return json.loads((ROOT / "films.json").read_text(encoding="utf-8"))


def model_client():
    load_dotenv(ROOT / ".env")
    client = openai.OpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
        api_key="ollama",
        timeout=165,
        max_retries=0,
    )
    return client, os.getenv("KINO_MODEL", "qwen3.5:4b")


def ask(client, model, query, films):
    catalog = json.dumps(films, ensure_ascii=False)
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"<каталог>\n{catalog}\n</каталог>\n<запрос>{query}</запрос>"},
    ]
    return client.chat.completions.parse(
        model=model,
        messages=messages,
        response_format=Answer,
        reasoning_effort="none",
        temperature=0,
        max_tokens=450,
    )


def check_answer(choice, catalog):
    if choice.finish_reason == "length":
        return "length", {}, []
    if choice.message.refusal:
        return "refusal", {}, []

    answer = choice.message.parsed
    if answer is None:
        return "invalid", {}, []
    rejected = list(dict.fromkeys(p.film_id for p in answer.picks if p.film_id not in catalog))
    if rejected:
        return "invalid", {}, rejected
    if answer.status == "no_match":
        return ("invalid" if answer.picks else "no_match"), {}, []
    if not answer.picks:
        return "invalid", {}, []

    selected = {}
    for film in answer.picks:
        selected.setdefault(film.film_id, film.why)
        if len(selected) == 3:
            break
    return "ok", selected, []


def pick(client, model, query, films):
    catalog = {film["id"]: film for film in films}
    started = perf_counter()
    entry = {"model": model, "request": query, "catalog_ids": list(catalog)}
    selected, rejected = {}, []
    try:
        reply = ask(client, model, query, films)
        if reply.usage is not None:
            entry["usage"] = reply.usage.model_dump()
        outcome, selected, rejected = check_answer(reply.choices[0], catalog)
    except (ValidationError, openai.APIResponseValidationError, IndexError):
        outcome = "invalid"
    except openai.LengthFinishReasonError as error:
        outcome = "length"
        if error.completion.usage is not None:
            entry["usage"] = error.completion.usage.model_dump()
    except openai.ContentFilterFinishReasonError:
        outcome = "refusal"
    except openai.APIConnectionError:
        outcome = "no_connection"
    except openai.APIStatusError as error:
        outcome = f"error_{error.status_code}"
    except openai.APIError:
        outcome = "error_api"

    entry["outcome"] = outcome
    entry["shown"] = list(selected)
    entry["seconds"] = round(perf_counter() - started, 3)
    if outcome == "invalid":
        entry["rejected"] = rejected
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if outcome != "ok":
        print(MESSAGES.get(outcome, f"Ошибка API ({outcome.removeprefix('error_')})."))
        return outcome, []

    for film_id, why in selected.items():
        film = catalog[film_id]
        print(f"{film['title']} ({film['year']}), {film['minutes']} мин.")
        print(film["description"])
        print(f"Почему: {why}\n")
    return outcome, list(selected)


def main():
    parser = argparse.ArgumentParser(description="Подбор фильмов из каталога")
    parser.add_argument("query", help="Что хочется посмотреть")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("Введите запрос.")
    client, model = model_client()
    pick(client, model, args.query, load_films())


if __name__ == "__main__":
    main()
