import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from esa_agent.ingest import chunk_html  # noqa: E402
from esa_agent.retrieval import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    with open(os.path.join(ROOT, "tests", "fixtures", "esa_sample.html"), encoding="utf-8") as f:
        return chunk_html(f.read())


@pytest.fixture(scope="session")
def retriever(chunks):
    return Retriever(chunks)
