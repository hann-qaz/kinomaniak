import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import kino
from check import matches


FILMS = [
    {"id": str(i), "title": f"Фильм {i}", "year": 2000 + i,
     "minutes": 90 + i, "description": f"Описание {i}"}
    for i in range(1, 6)
]


@pytest.fixture(autouse=True)
def log(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(kino, "LOG_PATH", path)
    return path


def client(*ids, status="ok", error=None, refusal=None, finish="stop"):
    def parse(**kwargs):
        if error:
            raise error
        schema = kwargs["response_format"]
        parsed = schema.model_validate({
            "status": status,
            "reason": "Подбор",
            "picks": [{"film_id": film_id, "why": "Похожая тема"} for film_id in ids],
        })
        message = SimpleNamespace(parsed=parsed, refusal=refusal)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None)

    completions = SimpleNamespace(parse=parse)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_unknown_id_rejects_whole_answer(log, capsys):
    assert kino.pick(client("1", "missing"), "test", "запрос", FILMS) == ("invalid", [])
    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["rejected"] == ["missing"]
    assert record["model"] == "test"
    assert "Фильм 1" not in capsys.readouterr().out


def test_deduplication_limit_and_catalog_text(capsys):
    assert kino.pick(client("2", "2", "1", "3", "4"), "test", "запрос", FILMS) == (
        "ok", ["2", "1", "3"],
    )
    output = capsys.readouterr().out
    assert output.count("Фильм 2") == 1
    assert "2002" in output and "92 мин." in output and "Описание 2" in output
    assert "Фильм 4" not in output


def test_checks_id_beyond_display_limit():
    assert kino.pick(client("1", "2", "3", "missing"), "test", "запрос", FILMS) == ("invalid", [])


def test_uses_passed_catalog():
    assert kino.pick(client("2"), "test", "запрос", FILMS[:1]) == ("invalid", [])


@pytest.mark.parametrize(("fake", "outcome"), [
    (client(status="no_match"), "no_match"),
    (client(status="unknown"), "invalid"),
    (client(), "invalid"),
    (client(refusal="Отказ"), "refusal"),
    (client(finish="length"), "length"),
])
def test_model_outcomes(fake, outcome):
    assert kino.pick(fake, "test", "запрос", FILMS) == (outcome, [])


request = httpx.Request("POST", "http://127.0.0.1:11434")
response = httpx.Response(503, request=request)


@pytest.mark.parametrize(("error", "outcome"), [
    (openai.APIConnectionError(request=request), "no_connection"),
    (openai.APIStatusError("Сервис недоступен", response=response, body=None), "error_503"),
])
def test_api_errors(error, outcome):
    assert kino.pick(client(error=error), "test", "запрос", FILMS) == (outcome, [])


def test_expectations():
    expect = {"must": ["1", "2"], "forbid": ["3"]}
    assert matches("ok", ["2"], expect)
    assert not matches("ok", ["1", "3"], expect)
    assert not matches("invalid", [], expect)
    assert matches("no_match", [], {"no_match": True})


def test_exclusion_hint():
    films = [
        {"id": "a", "title": "Исходный фильм"},
        {"id": "b", "title": "Марс", "topics": ["космос"]},
        {"id": "c", "title": "Другой фильм"},
    ]
    query = "Фильм как «Исходный фильм», но не про космос"
    assert kino.exclusion_hint(query, films) == ["a", "b"]
