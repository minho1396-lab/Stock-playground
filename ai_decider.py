import os

import httpx


async def should_execute(action: str, symbol: str, price: float | None) -> tuple[bool, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        return False, "AI is enabled but GEMINI_API_KEY is not configured"

    prompt = (
        "You are a conservative filter for a US stock trading signal, not a financial adviser. "
        "Reply with exactly one word: APPROVE or REJECT. "
        "Reject if any required information is missing or uncertain. "
        f"Signal action={action}; symbol={symbol}; current price={price or 'unknown'}."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(
            url,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 64},
            },
        )
        response.raise_for_status()
        candidates = response.json().get("candidates", [])
        if not candidates:
            return False, "Gemini returned no candidate"
        parts = candidates[0].get("content", {}).get("parts", [])
        content = " ".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        ).strip().upper()
        if content not in {"APPROVE", "REJECT"}:
            return False, "Gemini returned an invalid decision"
        return content == "APPROVE", f"Gemini returned {content}"
