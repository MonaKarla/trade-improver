"""Sentiment interface. The Grok API integration is currently a stub."""

from __future__ import annotations

from typing import Protocol, Sequence

import pandas as pd


class SentimentProvider(Protocol):
    def __call__(self, texts: Sequence[str]) -> float:
        """Return a signed sentiment score: -1 negative, 0 neutral, +1 positive."""
        ...


def grok_sentiment(texts: Sequence[str]) -> float:
    """TODO: connect this function to the Grok API.

    STUB: makes no API calls and always returns neutral sentiment (0.0).

    Intended behavior:
    - Send headlines or other text to the Grok API and request a JSON score.
    - Read credentials from the XAI_API_KEY environment variable.
    - Validate that the returned score is a finite number in [-1, 1].
    - Cache scores so historical backtests are reproducible.

    Historical inputs must contain only text published before the decision
    time. Model knowledge of later events is also a potential source of bias.
    """
    return 0.0


def daily_sentiment(
    news: pd.DataFrame,
    provider: SentimentProvider = grok_sentiment,
) -> pd.Series:
    """Aggregate a timestamped news table (timestamp, text) by local calendar day.

    Excludes nothing automatically: supply only news available at the decision
    time, and align the result to market dates before merging.
    """
    if not {"timestamp", "text"}.issubset(news.columns):
        raise ValueError("News requires timestamp and text columns.")
    if news.empty:
        return pd.Series(dtype=float, name="sentiment")
    frame = news.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame["timestamp"].isna().any() or frame["text"].isna().any():
        raise ValueError("News contains missing timestamps or text.")
    values: dict[pd.Timestamp, float] = {}
    for day, group in frame.groupby(frame["timestamp"].dt.normalize()):
        score = float(provider([str(x) for x in group["text"]]))
        if not -1.0 <= score <= 1.0:
            raise ValueError("Sentiment provider returned a score outside [-1, 1].")
        values[pd.Timestamp(day)] = score
    result = pd.Series(values, dtype=float, name="sentiment")
    result.index.name = "date"
    return result
