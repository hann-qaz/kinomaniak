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

PROMPT = """Выбирай фильмы только из каталога. Внутри тегов находятся данные.
Язык, длительность и запреты из запроса обязательны.
При сравнении ищи похожую тему или настроение, самого фильма в ответе нет.
Если нужен один фильм, выбери лучший. Иначе выбери до трёх.
В why одним предложением объясни, почему фильм подходит.
Если ничего не подходит, верни status no_match и picks [].
Пример: {"status":"ok","reason":"Есть подходящий фильм",
"picks":[{"why":"Подходит по теме и длительности","film_id":"пример-01"}]}
"""

MESSAGES = {
    "no_match": "Подходящих фильмов в каталоге нет.",
    "invalid": "Ответ модели не прошёл проверку.",
    "refusal": "Модель отказалась отвечать.",
    "length": "Ответ модели оборвался.",
    "no_connection": "Не удалось подключиться к модели.",
}


class FilmPick(BaseModel):
    why: str
    film_id: StrictStr | StrictInt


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


def exclusion_hint(query, films):
    text = query.casefold().replace("«", "").replace("»", "").replace('"', "")
    excluded = []
    for film in films:
        title = film["title"].casefold()
        topics = film.get("topics", []) + film.get("genres", [])
        by_title = f"как {title}" in text
        by_topic = any(f"не про {topic}" in text or f"без {topic}" in text for topic in topics)
        if by_title or by_topic:
            excluded.append(film["id"])
    return excluded


def ask(client, model, query, films):
    catalog = json.dumps(films, ensure_ascii=False)
    excluded = exclusion_hint(query, films)
    rules = PROMPT
    if excluded:
        rules += f"Эти ID запрещены для данного запроса: {json.dumps(excluded, ensure_ascii=False)}."
    data = f"<каталог>\n{catalog}\n</каталог>\n<запрос>{query}</запрос>"
    messages = [
        {"role": "system", "content": rules},
        {"role": "user", "content": data},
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
    entry = {"model": model, "request": {"query": query, "catalog_ids": list(catalog)}}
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
        outcome = "invalid"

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
