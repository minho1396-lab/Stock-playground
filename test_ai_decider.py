import asyncio

import ai_decider


class FakeResponse:
    def __init__(self, content: str):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "candidates": [
                {"content": {"parts": [{"text": self.content}]}}
            ]
        }


class FakeAsyncClient:
    def __init__(self, response: FakeResponse, **kwargs):
        self.response = response
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, headers, json):
        expected_model = self.kwargs.get("expected_model", "gemini-3.5-flash-lite")
        assert url.endswith(f"/models/{expected_model}:generateContent")
        assert headers["x-goog-api-key"] == "test-key"
        assert json["contents"][0]["parts"][0]["text"]
        return self.response


def test_gemini_approval(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr(
        ai_decider.httpx,
        "AsyncClient",
        lambda **kwargs: FakeAsyncClient(
            FakeResponse("APPROVE"), expected_model="gemini-2.5-flash", **kwargs
        ),
    )

    approved, reason = asyncio.run(
        ai_decider.should_execute("BUY", "AAPL", 200.0)
    )

    assert approved is True
    assert reason == "Gemini returned APPROVE"


def test_unexpected_gemini_response_fails_closed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(
        ai_decider.httpx,
        "AsyncClient",
        lambda **kwargs: FakeAsyncClient(
            FakeResponse("Maybe"), expected_model="gemini-3.5-flash-lite", **kwargs
        ),
    )

    approved, reason = asyncio.run(
        ai_decider.should_execute("BUY", "AAPL", 200.0)
    )

    assert approved is False
    assert reason == "Gemini returned an invalid decision"


def test_extract_json_and_thought_parts_resilience():
    parts = [
        {"thought": True, "text": "Let me analyze {some draft} before answering."},
        {"text": '{"decision": "APPROVE", "score": 78, "reason": "양호",}'},
    ]
    joined = ai_decider._join_response_parts(parts)
    parsed = ai_decider._extract_json_object(joined)
    assert parsed["decision"] == "APPROVE"
    assert parsed["score"] == 78

    noisy = 'note {ignore} {"decision": "REJECT", "score": 40, "reason": "보류"}'
    parsed_noisy = ai_decider._extract_json_object(noisy)
    assert parsed_noisy["decision"] == "REJECT"
