from esa_agent.ingest import chapter_url, chunk_html


def test_chunks_keep_chapter_section_and_link(chunks):
    chapters = {c["chapter"] for c in chunks}
    assert chapters == {"Hours of work", "Overtime pay", "Vacation", "Public holidays", "Termination of employment"}
    eating = next(c for c in chunks if c["section"] == "Eating periods")
    assert eating["chapter"] == "Hours of work" and "30-minute" in eating["text"]
    assert all(c["id"].startswith("c") for c in chunks)


def test_chapter_urls_follow_ontario_slugs():
    assert chapter_url("Termination of employment").endswith("/termination-employment")
    assert chapter_url("Hours of work").endswith("/hours-work")
    assert chapter_url("Overtime pay").endswith("/overtime-pay")


def test_tables_are_kept_as_rows(chunks):
    notice = next(c for c in chunks if c["section"] == "Written notice of termination")
    assert "8 years or more | 8 weeks" in notice["text"]


def test_long_sections_are_split():
    body = "".join("<p>%s</p>" % ("word " * 200) for _ in range(4))
    out = chunk_html("<main><h1>Guide</h1><h2>Chapter</h2>%s<h2>Other</h2><p>x</p></main>" % body)
    assert len([c for c in out if c["chapter"] == "Chapter"]) == 4


def test_hybrid_finds_the_right_chapter(retriever):
    top = retriever.search("how many weeks can I average hours for overtime", k=1)[0]
    assert top["chapter"] == "Overtime pay"
    assert retriever.search("Boxing Day", k=1, mode="bm25")[0]["chapter"] == "Public holidays"


def test_unrelated_query_returns_nothing(retriever):
    assert retriever.search("quantum chromodynamics", k=3) == []


def _read(name):
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "fixtures", name), encoding="utf-8") as f:
        return f.read()


def test_chapter_page_uses_its_own_url_and_skips_nav():
    from esa_agent.ingest import chunk_page
    out = chunk_page(_read("chapter_page.html"))
    assert {c["chapter"] for c in out} == {"Overtime pay"}
    assert [c["section"] for c in out] == ["Overtime pay", "No overtime on a daily basis", "Averaging agreements"]
    assert all(c["url"].endswith("/overtime-pay") for c in out)
    assert not any("Updated" in c["text"] for c in out)


def test_chapter_links_from_index():
    from esa_agent.ingest import chapter_links
    links = chapter_links(_read("guide_index.html"))
    assert links == ["https://www.ontario.ca/document/your-guide-employment-standards-act-0/overtime-pay",
                     "https://www.ontario.ca/document/your-guide-employment-standards-act-0/vacation"]
