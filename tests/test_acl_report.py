"""Voice to a real DOCX. The browser, conference data and model are isolated test doubles."""
import asyncio
from dataclasses import replace
from datetime import date
import os

from docx import Document
import pytest

from openskidive import notes, papers, reading
from openskidive.reading import Link, Page
from test_live_voice import sample
from test_scheduler import make, running


COMMAND = "打开 OpenReview，随便找一篇 ACL 论文，复制摘要到 Word，在摘要下面用中文写一段研究贡献分析，把其中的创新点加粗，然后保存文档。"
VENUE = f"https://openreview.net/group?id=aclweb.org/ACL/{date.today().year}/Conference"
URL = "https://openreview.net/forum?id=Example123"
TITLE = "A retrieval study for document translation"
ABSTRACT = ("We study translation of technical documents. We retrieve previous translations "
            "only for uncertain words and evaluate term consistency across three domains.")
ANALYSIS = "研究针对术语一致性问题，提出**按需检索**，结合**此前译文**消解歧义，在三个领域检验术语一致性。"
LIST = Page(VENUE, "ACL Conference | OpenReview", (
    Link("Download", "https://openreview.net/pdf?id=Example123"),
    Link("Off-site", "https://openreview.net.example.org/forum?id=Example123"),
    Link(TITLE, URL+"&referrer=other")))
PAPER = Page(URL, TITLE+" | OpenReview", (), "Abstract:\n"+ABSTRACT+"\nKeywords: Test")


def scene(monkeypatch, tmp_path, *, source=None, allow=True):
    ui = []
    s, r = make(scheduler=True, precompute=False, notes_dir=tmp_path, document=source,
                allow_click=allow, speech_event=lambda *a: ui.append(a))
    r.opened, r.page = [], None
    r.copies = []
    async def open_copy(turn, path, current):
        assert current() and path == s.document and path != source and path.is_file()
        r.copies.append(path)
        turn.steps += 1
        r.window = 88
        return "document_ready"
    r.open_document = open_copy
    r.is_browser = lambda hwnd: hwnd == 12
    r.research_page = lambda hwnd: r.is_browser(hwnd)
    def launch(url):
        r.opened.append(url)
        r.window, r.page = 12, LIST
    def follow(hwnd, page, link, current, *, reveal=False):
        assert current() and page is r.page and link.url.startswith(URL)
        if not reveal:
            r.opened.append(link.url)
            r.page = PAPER
    async def contribute(title, abstract):
        assert (title, abstract) == (TITLE, ABSTRACT)
        return ANALYSIS
    r.contribution = contribute
    monkeypatch.setattr(os, "startfile", launch, raising=False)
    monkeypatch.setattr(reading, "read", lambda *a, **k: r.page)
    monkeypatch.setattr(reading, "follow", follow)
    return s, r, ui


async def speak(s, text=COMMAND):
    async with running(s):
        s.voice.final(sample(s), text)
        await asyncio.wait_for(s.done.wait(), 4)
    return s.current.status


def verify(path, *, title=TITLE, abstract=ABSTRACT, analysis=ANALYSIS):
    doc = Document(path)
    tail = doc.paragraphs[-6:]
    assert [p.text for p in tail[2:]] == ["Abstract", abstract, "研究贡献分析", analysis.replace("**", "")]
    assert tail[0].text == title and not tail[3].runs[0].bold
    assert [r.text for r in tail[5].runs if r.bold] == analysis.split("**")[1::2]
    assert [rel.target_ref for rel in doc.part.rels.values() if rel.is_external] == [URL]


def test_full_voice_report(monkeypatch, tmp_path):
    s, r, ui = scene(monkeypatch, tmp_path)
    assert asyncio.run(speak(s)) == "verified", (r.logs, ui)
    assert len(r.opened) == 2 and r.opened[0].split("#")[0] == VENUE
    assert not r.events and not r.requests  # no stray Save shortcut or model navigation
    assert list(tmp_path.iterdir()) == [s.document]
    assert r.copies == [s.document]
    verify(s.document)
    assert [v for k, v in ui if k == "answer"] == [ANALYSIS.replace("**", "")]
    assert ABSTRACT not in repr(r.logs) and ANALYSIS not in repr(r.logs)


@pytest.mark.parametrize("pieces", [COMMAND.split("，"), COMMAND.split("，", 2),
                                    COMMAND.replace("ACL", "A C L").replace("OpenReview", "Open Review").rsplit("，", 1)])
def test_split_report_is_one_turn(monkeypatch, tmp_path, pieces):
    async def run():
        s, r, ui = scene(monkeypatch, tmp_path)
        async with running(s):
            for part in pieces[:-1]:
                s.voice.final(sample(s), part + "。")
                assert not s.current and not s.ready.is_set()
            s.voice.final(sample(s), pieces[-1])
            await asyncio.wait_for(s.done.wait(), 4)
        assert s.current.status == "verified", (r.logs, ui)
        assert len(r.rows) == 1 and len(r.opened) == 2 and not r.events and not r.requests
        assert list(tmp_path.iterdir()) == [s.document]
        verify(s.document)
    asyncio.run(run())


@pytest.mark.parametrize("count", [2, 3])
def test_openreview_shorter_request(monkeypatch, tmp_path, count):
    s, r, ui = scene(monkeypatch, tmp_path)
    assert asyncio.run(speak(s, "，".join(COMMAND.split("，")[:count]))) == "verified", (r.logs, ui)
    assert len(r.opened) == 2 and r.opened[0].startswith(VENUE)
    assert not r.events and not r.requests
    assert not any(k == "answer" for k, _ in ui)
    if count == 2:
        assert not list(tmp_path.iterdir())
    else:
        assert [p.text for p in Document(s.document).paragraphs][-1] == ABSTRACT


@pytest.mark.parametrize("mode", ["stop", "focus", "blocked", "unrelated"])
def test_report_buffer_cannot_commit_stale_writes(monkeypatch, tmp_path, mode):
    async def run():
        s, r, _ = scene(monkeypatch, tmp_path)
        async with running(s):
            s.voice.final(sample(s), COMMAND.rsplit("，", 1)[0])
            assert s.voice.prefix and not s.ready.is_set()
            if mode == "focus":
                r.window = 88
                await asyncio.sleep(1.4)
            elif mode == "unrelated":
                s.voice.final(sample(s), "向右")
                await asyncio.wait_for(s.done.wait(), 1)
                assert len(r.events) == 1 and r.events[0][2]["key"] == "right"
            else:
                s.voice.final(sample(s), "停止" if mode == "stop" else "不要保存")
            assert not s.voice.prefix and s.ready.is_set()
            assert not r.opened and not list(tmp_path.iterdir())
    asyncio.run(run())


def test_append_to_selected_copy(monkeypatch, tmp_path):
    original = tmp_path / "draft.docx"
    doc = Document()
    doc.add_paragraph("My existing text")
    doc.save(original)
    before = original.read_bytes()
    s, r, _ = scene(monkeypatch, tmp_path, source=original)
    r.window, r.page = 12, LIST
    assert asyncio.run(speak(s, COMMAND.replace("OpenReview", "Open Review").replace("ACL", "A C L"))) == "verified"
    assert s.document != original and original.read_bytes() == before
    assert Document(s.document).paragraphs[0].text == "My existing text"
    verify(s.document)


@pytest.mark.parametrize("enabled,allow,expected", [(False, True, "preview"), (True, False, "click_disabled")])
def test_preview_and_no_click(monkeypatch, tmp_path, enabled, allow, expected):
    s, r, _ = scene(monkeypatch, tmp_path, allow=allow)
    r.enabled = enabled
    assert asyncio.run(speak(s)) == expected
    assert not r.opened and not r.events and not list(tmp_path.iterdir())


@pytest.mark.parametrize("reason", ["analysis_failed", "target_changed", "lost_focus", "document_changed"])
def test_failed_report_never_commits(monkeypatch, tmp_path, reason):
    source = tmp_path / "original.docx"
    Document().save(source)
    s, r, ui = scene(monkeypatch, tmp_path, source=source)
    async def contribute(*args):
        if reason == "analysis_failed":
            return "分析没有标注创新点。"
        if reason == "target_changed":
            r.page = replace(PAPER, body=PAPER.body.replace("three", "four"))
        if reason == "lost_focus":
            r.window = 99
        if reason == "document_changed":
            s.document = None
        return ANALYSIS
    r.contribution = contribute
    assert asyncio.run(speak(s)) == reason
    assert list(tmp_path.iterdir()) == [source]
    assert not any(k in ("document", "answer") for k, _ in ui)


def test_cancel_before_commit(monkeypatch, tmp_path):
    async def run():
        s, r, _ = scene(monkeypatch, tmp_path)
        started = asyncio.Event()
        async def generating(*args):
            started.set()
            await asyncio.Event().wait()
        r.contribution = generating
        async with running(s):
            s.voice.final(sample(s), COMMAND)
            await asyncio.wait_for(started.wait(), 3)
            s.voice.final(sample(s), "Stop")
            assert s.current.status == "stopped"
        assert not list(tmp_path.iterdir())
    asyncio.run(run())


def test_challenge(monkeypatch, tmp_path):
    s, r, _ = scene(monkeypatch, tmp_path)
    monkeypatch.setattr(papers, "CHALLENGE_WAIT", 0)
    monkeypatch.setattr(reading, "read", lambda *a, **k: Page(
        "https://openreview.net/challenge?redirect=xx", "Verifying your browser | OpenReview"))
    assert asyncio.run(speak(s)) == "browser_challenge"
    assert len(r.opened) == 1 and not list(tmp_path.iterdir())


def test_resume_same_window_after_challenge(monkeypatch, tmp_path):
    s, r, ui = scene(monkeypatch, tmp_path)
    pages = [Page(VENUE, "Verifying your browser | OpenReview")]
    monkeypatch.setattr(reading, "read", lambda *a, **k: pages.pop() if pages else r.page)
    assert asyncio.run(speak(s)) == "verified"
    assert len(r.opened) == 2 and any("verification" in msg for k, msg in ui if k == "action")
    verify(s.document)


def test_scope_and_bad_analysis():
    req = papers.openreview_report(COMMAND)
    assert req.report and not req.any_acl
    assert papers.openreview_report(COMMAND.replace("然后保存", "最后保存")) == req
    assert papers.openreview_report(COMMAND.replace("摘要", "Abstract")) == req
    assert not papers.openreview_report("打开 OpenReview")
    assert not papers.openreview_report("帮我复制论文摘要到文档")
    for url in (VENUE.replace("Conference", "Workshop"), VENUE+"#tab-reject",
                VENUE.replace("ACL/", "EMNLP/"), reading.ACL_COLLECTION):
        assert not papers.first(replace(LIST, url=url), req)
    for invalid in ("", "No Chinese **innovation** here.", "**整段都被加粗且没有解释**", "无格式",
                    "一句中文说明说明说明说明**漏掉了标记", None):
        with pytest.raises(ValueError, match="analysis_failed"):
            notes.contribution_runs(invalid)
    with pytest.raises(ValueError, match="invalid_site"):
        reading.open_acl("2026&redirect=other")


@pytest.mark.parametrize("heading", ["Response To Metareview", "Response to Meta-Review",
                                     "Copyright PDF", "Author Response"])
def test_openreview_abstract_excludes_post_review_fields(heading):
    body = f"Abstract:\n\n{ABSTRACT} Speedup was 3.22 \n×\n.\n\n{heading}:\nPrivate reply\nSubmission Number: 1"
    assert papers.extract(replace(PAPER, body=body)) == (TITLE, ABSTRACT + " Speedup was 3.22×.")
