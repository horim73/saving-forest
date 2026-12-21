"""Hands the chosen action to the graph as the way it continues."""

from __future__ import annotations

from typing import TypedDict


class Output(TypedDict):
    outcome: str


def run(ctx, action: str) -> Output:
    return Output(outcome=action)
