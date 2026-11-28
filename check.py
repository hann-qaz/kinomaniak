import argparse
import json
from collections import Counter

from pydantic import BaseModel

from kino import LOG_PATH, ROOT, load_films, model_client, pick


class FilmFact(BaseModel):
    title: str
    year: int
    minutes: int


class FilmFacts(BaseModel):
    films: list[FilmFact]


def matches(outcome, ids, expect):
    if expect.get("no_match"):
        return outcome == "no_match"
    if outcome != "ok":
        return False
    must = set(expect.get("must", []))
    forbid = set(expect.get("forbid", []))
    return (not must or bool(must.intersection(ids))) and not forbid.intersection(ids)


def run_queries(client, model, films):
    queries = json.loads((ROOT / "queries.json").read_text(encoding="utf-8"))
    log_start = LOG_PATH.stat().st_size if LOG_PATH.exists() else 0
    outcomes = Counter()
    checked = passed = 0

    for item in queries:
        query = item["query"]
        print(f"\nЗапрос: {query}")
        outcome, ids = pick(client, model, query, films)
        outcomes[outcome] += 1
        if expect := item.get("expect"):
            checked += 1
            correct = matches(outcome, ids, expect)
            passed += correct
            print("Ожидание:", "выполнено" if correct else "не выполнено")

    with LOG_PATH.open(encoding="utf-8") as log:
        log.seek(log_start)
        rejected = sum(len(json.loads(line).get("rejected", [])) for line in log)
    print("\nИсходы:", ", ".join(f"{key}={outcomes[key]}" for key in ("ok", "no_match", "invalid")))
    other = {key: count for key, count in outcomes.items() if key not in {"ok", "no_match", "invalid"}}
    if other:
        print("Другие исходы:", other)
    print(f"Чужих ID: {rejected}")
    print(f"Ожиданий выполнено: {passed} из {checked}")


def memory_test(client, model, films):
    sample = [film for film in films if film["id"].startswith("f-")][:10]
    titles = [film["title"] for film in sample]
    reply = client.chat.completions.parse(
        model=model,
        messages=[{"role": "user", "content": (
            "Укажи год выхода и длительность в минутах. "
            f"Сохрани названия как в списке: {json.dumps(titles, ensure_ascii=False)}"
        )}],
        response_format=FilmFacts,
        reasoning_effort="none",
        temperature=0,
    )
    answer = reply.choices[0].message.parsed
    if answer is None:
        raise ValueError("Модель не вернула данные для опыта.")
    guesses = {film.title: (film.year, film.minutes) for film in answer.films}
    different = wrong_year = wrong_minutes = missing = 0
    for film in sample:
        title = film["title"]
        expected = (film["year"], film["minutes"])
        actual = guesses.get(title)
        if actual is None:
            missing += 1
        else:
            wrong_year += actual[0] != expected[0]
            wrong_minutes += actual[1] != expected[1]
        different += actual != expected
        print(f"{title}: {actual} / каталог {expected}")
    print(f"Фильмов с расхождениями: {different} из {len(sample)}")
    print(f"Неверный год: {wrong_year}, неверная длительность: {wrong_minutes}, без ответа: {missing}")


def main():
    parser = argparse.ArgumentParser(description="Проверка подбора фильмов")
    parser.add_argument("--memory", action="store_true", help="Сравнить ответы по памяти с каталогом")
    args = parser.parse_args()
    client, model = model_client()
    films = load_films()
    if args.memory:
        memory_test(client, model, films)
    else:
        run_queries(client, model, films)


if __name__ == "__main__":
    main()
