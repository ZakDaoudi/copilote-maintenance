import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from copilote.api import assistant as assistant_api
from copilote.api.main import app
from copilote.api.ratelimit import RateLimiter
from copilote.rag.assistant import FICTIONAL_NOTICE, REFUSAL, Assistant
from copilote.rag.store import SearchHit

HITS = [
    SearchHit("manuel_fictif/01.md", "Manuel", "Températures > T50", "T50 monte en fin de vie.",
              True, 0.03),
    SearchHit("nasa/readme.txt", "Readme", "readme", "FD001 compte 100 moteurs.", False, 0.02),
]  # fmt: skip


class FakeClient:
    """Imite client.chat.completions.create et mémorise les messages envoyés."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        message = SimpleNamespace(content=json.dumps(self.payload))
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def make(payload, hits=HITS):
    client = FakeClient(payload)
    return Assistant(lambda q, k: hits, client, "gpt-test"), client


def test_answer_with_valid_citations():
    bot, client = make({"answerable": True, "answer": "T50 augmente [1].", "citations": [1, 1]})
    result = bot.ask("Pourquoi T50 augmente ?")
    assert result.answerable
    assert [s.ref for s in result.sources] == [1]
    assert result.sources[0].fictional
    assert result.answer.endswith(FICTIONAL_NOTICE)
    assert result.prompt_tokens == 120
    prompt = client.calls[0][1]["content"]
    assert "[1] (source : manuel_fictif/01.md — Températures > T50 — FICTIF)" in prompt
    assert "Question : Pourquoi T50 augmente ?" in prompt


def test_out_of_range_citations_are_refused():
    bot, _ = make({"answerable": True, "answer": "Inventé [7].", "citations": [7]})
    result = bot.ask("Question ?")
    assert not result.answerable
    assert result.answer == REFUSAL
    assert result.sources == []


def test_model_refusal_is_kept():
    bot, _ = make({"answerable": False, "answer": REFUSAL, "citations": []})
    assert bot.ask("Prix du kérosène ?").answer == REFUSAL


def test_no_passage_means_no_llm_call():
    bot, client = make({"answerable": True, "answer": "x", "citations": [1]}, hits=[])
    assert not bot.ask("Question ?").answerable
    assert client.calls == []


@pytest.fixture
def api(monkeypatch):
    bot, _ = make({"answerable": True, "answer": "Réponse [2].", "citations": [2]})
    app.dependency_overrides[assistant_api.get_assistant] = lambda: bot
    monkeypatch.setattr(assistant_api, "limiter", RateLimiter(per_ip=2, window_s=60, daily=100))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_endpoint(api):
    response = api.post("/assistant/ask", json={"question": "Combien de moteurs dans FD001 ?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answerable"] and body["model"] == "gpt-test"
    assert body["answer"] == "Réponse [2]."  # source réelle : pas de mention « fictif »
    assert body["sources"][0]["source"] == "nasa/readme.txt"
    assert not body["sources"][0]["fictional"]


def test_ask_validates_question(api):
    assert api.post("/assistant/ask", json={"question": "a"}).status_code == 422
    assert api.post("/assistant/ask", json={"question": "x" * 501}).status_code == 422


def test_ask_is_rate_limited(api):
    for _ in range(2):
        assert api.post("/assistant/ask", json={"question": "Question ?"}).status_code == 200
    response = api.post("/assistant/ask", json={"question": "Question ?"})
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


def test_spoofed_forwarded_for_does_not_bypass_limit(api):
    """Le client ne contrôle que la partie gauche de X-Forwarded-For : elle est ignorée."""
    real = "203.0.113.7"
    codes = [
        api.post(
            "/assistant/ask",
            json={"question": "Question ?"},
            headers={"X-Forwarded-For": f"10.0.0.{i}, {real}"},
        ).status_code
        for i in range(3)
    ]
    assert codes == [200, 200, 429]


def test_daily_cap():
    limiter = RateLimiter(per_ip=100, window_s=60, daily=2)
    assert limiter.check("a")[0] and limiter.check("b")[0]
    assert not limiter.check("c")[0]
