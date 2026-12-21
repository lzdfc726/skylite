"""Offline acceptance of the voice -> research -> document path with recorded-style UIA data."""
import asyncio

from docx import Document
import pytest

from openskidive import notes, papers, reading
from openskidive.reading import Link, Page
from test_live_voice import sample
from test_scheduler import make, running, until

HOME = "https://openreview.net/"
ACL = HOME+"group?id=aclweb.org/ACL/2025/Conference"
PAPER = HOME+"forum?id=DocTest123"
TEXT = "We evaluated policy performance on two datasets. The new system improved accuracy."
LIST = Page(ACL, "ACL 2025 Conference | OpenReview", (
    Link("News", HOME+"forum/announcement"),
    Link("Download", HOME+"pdf?id=DocTest123"),
    Link("Author Name", HOME+"profile?id=Foo"),
    Link("Fake title", "https://openreview.net.example.org/forum?id=Sketchy123"),
    Link("First study", PAPER+"&referrer=other"),
    Link("Second study", HOME+"forum?id=DocTest456")))
ARTICLE = Page(PAPER, "First study | OpenReview", (), "Log in\nAbstract:\n"+TEXT+"\nKeywords: Test\nFooter")


def test_venue_identity_and_year():
    old = Link("CVPR", HOME+"group?id=cv-foundation.org/CVPR")
    new = Link("CVPR", HOME+"group?id=thecvf.com/CVPR")
    assert papers.venue_link(Page(HOME, "Venues", (old, new)), papers.parse("Click on C V P R.")) == new
    track = Link("ACL 2025 Workshop", ACL.replace("Conference", "Workshop"))
    main = Link("ACL 2025 Conference", ACL)
    page = Page(ACL.rsplit("/", 1)[0], "ACL 2025", (track, main))
    assert papers.venue_link(page, papers.parse("选择 ACL 2025 会议")) == main
    assert not papers.venue_link(page, papers.parse("选择 ACL 2024 会议"))
    assert not papers.first(LIST, papers.parse("Open any CVPR paper"))
    assert not papers.first(LIST, papers.parse("Open an ACL 2026 paper"))
    assert papers.parse("帮我随便点开一篇ACL论文").any_acl
    assert not papers.parse("帮我随便点开本页一篇ACL论文").any_acl
    assert not papers.parse("Open any ACL paper on OpenReview").any_acl
    with pytest.raises(ValueError):
        papers.parse("Open the second paper")


@pytest.mark.parametrize("speech", ["点开页面第一篇论文", "Open the first paper", "帮我随便点开一篇ACL论文"])
def test_first_paper(speech):
    assert papers.first(LIST, papers.parse(speech)).name == "First study"
    assert papers.extract(ARTICLE) == ("First study", TEXT)
    assert not reading.allowed("https://openreview.net@bad.example/forum?id=12345")
    assert not reading.allowed("http://aclanthology.org/2025.acl-long.1/")
    assert not papers.is_paper("https://aclanthology.org/2025.acl-long.0/")


def fixture(monkeypatch, tmp_path, **kwargs):
    events = []
    s, r = make(scheduler=True, precompute=False, notes_dir=tmp_path,
                speech_event=lambda *a: events.append(a), **kwargs)
    r.is_browser = r.research_page = lambda _: True
    r.pages = [LIST]
    r.opened = []
    async def open_doc(turn, path, current):
        assert current() and path.is_absolute() and path.is_file()
        assert path == s.document and path.parent == tmp_path
        assert Document(path).paragraphs[-1].text == TEXT
        r.opened.append(path)
        r.window = 88
        turn.steps += 1
        return "document_ready"
    r.open_document = open_doc
    def follow(hwnd, page, link, current, *, reveal=False):
        assert current() and page is LIST and link.name == "First study"
        if not reveal:
            r.pages.append(ARTICLE)
    monkeypatch.setattr(reading, "read", lambda *a, **k: r.pages[-1])
    monkeypatch.setattr(reading, "follow", follow)
    return s, r, events


COMMAND = "帮我点开第一篇论文，复制摘要到文档，告诉我这篇论文做了什么。"


@pytest.mark.parametrize("text", [
    "把abstract复制到文档里面", "把 Abstract 复制到文档里面。", "帮我把这个Abstract复制粘贴到文档里",
    "把这篇论文的Ａｂｓｔｒａｃｔ复制到Word", "把摘要粘贴到WPS里", "Abstract复制到文档里",
    "Copy the abstract to a Word document.", "将Abstract拷贝到文档里",
])
def test_current_abstract_opens_only_the_saved_copy(monkeypatch, tmp_path, text):
    async def run():
        src = tmp_path / "original.docx"
        doc = Document()
        doc.add_paragraph("My draft")
        doc.save(src)
        original = src.read_bytes()
        s, r, events = fixture(monkeypatch, tmp_path, document=src)
        r.pages = [ARTICLE]
        r.research_page = lambda _: False  # A long window title can hide the site name.
        async with running(s):
            s.voice.final(sample(s), text)
            await asyncio.wait_for(s.done.wait(), 2)
        assert s.current.status == "verified", (r.logs, events)
        assert r.opened == [s.document] and s.document != src
        assert src.read_bytes() == original and len(list(tmp_path.iterdir())) == 2
        assert Document(s.document).paragraphs[0].text == "My draft"
        assert [k for k, _ in events if k in ("document", "opened_document")] == ["document", "opened_document"]
        assert s.current.window == 88 and not r.requests and not r.events
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["failed", "unverified", "preview", "wrong_app", "blocked"])
def test_abstract_copy_failure_is_clear(monkeypatch, tmp_path, reason):
    async def run():
        s, r, events = fixture(monkeypatch, tmp_path)
        r.pages = [ARTICLE]
        r.enabled = reason != "preview"
        r.is_browser = lambda _: reason != "wrong_app"
        async def open_doc(turn, path, current):
            r.opened.append(path)
            if reason == "failed":
                raise OSError("no viewer")
            return "dispatched"
        r.open_document = open_doc
        async with running(s):
            s.voice.final(sample(s), ("不要" if reason == "blocked" else "") + "把abstract复制到文档里面")
            if reason != "blocked":
                await asyncio.wait_for(s.done.wait(), 2)
        if reason in ("preview", "wrong_app", "blocked"):
            assert not r.opened and not list(tmp_path.iterdir())
        else:
            assert s.current.status == "copy_saved" and r.opened == [s.document]
            assert list(tmp_path.iterdir()) == [s.document]
            assert Document(s.document).paragraphs[-1].text == TEXT
            assert not any(k == "opened_document" for k, _ in events)
        assert not r.requests and not r.events
    asyncio.run(run())


def test_abstract_boundaries():
    for text in ["把Abstractly复制到文档", "把Nonabstract复制到Word", "把Abstract复制到Password",
                 "copy abstract to clipboard", "打开 Word 文档"]:
        assert not papers.copies_abstract(text)


def test_voice_to_word(monkeypatch, tmp_path):
    async def run():
        s, r, events = fixture(monkeypatch, tmp_path)
        async def explain(title, body, zh):
            assert zh and title == "First study" and body == TEXT
            return "研究比较了两个数据集上的准确率。"
        r.summarize = explain
        async with running(s):
            s.voice.final(sample(s), COMMAND)
            await asyncio.wait_for(s.done.wait(), 4)
            assert s.current.status == "verified"
            assert len(r.pages) == 2 and not r.events
            assert [v for k, v in events if k == "answer"] == ["研究比较了两个数据集上的准确率。"]
            assert s.document.parent == tmp_path
            doc = Document(s.document)
            assert doc.paragraphs[-1].text == TEXT
            assert [rel.target_ref for rel in doc.part.rels.values() if rel.is_external] == [PAPER]
            assert TEXT not in repr(r.logs) and "First study" not in repr(r.logs)
    asyncio.run(run())


def test_stop_during_summary_releases_executor(monkeypatch, tmp_path):
    async def run():
        s, r, _ = fixture(monkeypatch, tmp_path)
        called = asyncio.Event()
        async def explain(*args):
            called.set()
            await asyncio.Event().wait()
        r.summarize = explain
        async with running(s):
            s.voice.final(sample(s), COMMAND)
            await asyncio.wait_for(called.wait(), 3)
            s.voice.final(sample(s), "Stop")
            assert s.current.status == "stopped"
            s.voice.final(sample(s), "Scroll down.")
            await until(lambda: r.events)
            assert r.events[0][1] == "scroll" and not list(tmp_path.iterdir())
    asyncio.run(run())


@pytest.mark.parametrize("enabled,allow,status", [(False, True, "preview"), (True, False, "click_disabled")])
def test_no_unauthorized_writes(monkeypatch, tmp_path, enabled, allow, status):
    async def run():
        s, r, _ = fixture(monkeypatch, tmp_path, allow_click=allow)
        r.enabled = enabled
        async with running(s):
            s.voice.final(sample(s), COMMAND)
            await until(s.done.is_set)
            assert s.current.status == status
            assert r.pages == [LIST] and not list(tmp_path.iterdir())
    asyncio.run(run())


def test_word_edit_keeps_source_and_styling(tmp_path):
    doc = Document()
    p = doc.add_paragraph("Team review on ")
    p.add_run("Mon").bold = True
    p.add_run("day.")
    path = tmp_path/"source.docx"
    doc.save(path)
    data = notes.replace(path, notes.edit_request("Replace Monday with Friday in the document."))
    out = notes.save(data, tmp_path)
    assert Document(path).paragraphs[0].text == "Team review on Monday."
    edited = Document(out).paragraphs[0]
    assert edited.text == "Team review on Friday." and edited.runs[1].bold
    doc.add_paragraph("Monday")
    doc.save(path)
    with pytest.raises(ValueError, match="ambiguous_target"):
        notes.replace(path, notes.edit_request("把文档中的 Monday 改成 Friday"))
    with pytest.raises(ValueError, match="text_not_found"):
        notes.replace(path, notes.Edit("Unknown", "B"))
