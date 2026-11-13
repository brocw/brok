"""Registers brok with Inspect (via the `inspect_ai` entry point in pyproject.toml)."""

from inspect_ai.model import modelapi


@modelapi(name="brok")
def brok():
    from .inspect_provider import BrokModelAPI

    return BrokModelAPI
