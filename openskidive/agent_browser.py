"""Isolated public retrieval. Script-free except for explicit user verification."""
import asyncio
from dataclasses import dataclass
import os
import re
from urllib.parse import parse_qs, quote_plus, urlsplit, unquote
from urllib.request import getproxies, proxy_bypass

from lxml import html
from . import search


@dataclass(frozen=True)
class Article:
    url: str
    title: str
    abstract: str
    year: int
    venue: str = ""


ARXIV = "https://arxiv.org"
PUBMED = "https://pubmed.ncbi.nlm.nih.gov"
SCHOLAR = search.PROVIDERS["scholar"].endpoint


def material(sources):
    if any(s.url.startswith(SCHOLAR) for s in sources if s.url):
        return "includes_search_snippets"
    return "abstracts" if sources and sources[0].url else "notes"


ABS = re.compile(r"https://arxiv\.org/abs/(?:[a-zA-Z.-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?")
PMID = re.compile(r"https://pubmed\.ncbi\.nlm\.nih\.gov/\d{1,10}/?")


def clean(text):
    return " ".join(text.split())


def canonical(url):
    if ABS.fullmatch(url):
        return re.sub(r"v\d+$", "", url)
    if PMID.fullmatch(url):
        return url.rstrip("/") + "/"
    if url.startswith(SCHOLAR):
        # A quotation links back to a Scholar title search. Never promote an
        # arbitrary publisher URL from HTML into a trusted document link.
        query = parse_qs(urlsplit(url).query).get("q", [])
        if (len(query) == 1 and re.fullmatch(r'"[^"\r\n]{1,300}"', query[0])
                and query[0].isprintable() and url == SCHOLAR + quote_plus(query[0])):
            return url
    raise ValueError("invalid_source")


def permitted(url):
    if url.startswith(SCHOLAR):
        try:
            return search.validated_url(url)
        except ValueError:
            return False
    parts = urlsplit(url)
    return (bool(ABS.fullmatch(url) or PMID.fullmatch(url))
            or parts.scheme == "https" and not parts.fragment and (
                parts.netloc == "arxiv.org" and parts.path == "/search/" and parts.query.startswith("query=")
                or parts.netloc == "pubmed.ncbi.nlm.nih.gov" and parts.path == "/" and parts.query.startswith("term=")))


def links(raw, base, subject=""):
    doc = html.fromstring(raw)
    path = ('//li[contains(@class,"arxiv-result")]' if base == ARXIV else
            '//a[contains(@class,"docsum-title")]')
    phrase = clean(subject).casefold()
    found = {}
    for row in doc.xpath(path):
        # Rank the full result page before truncation. A broad token match
        # should not exhaust the reader budget ahead of an exact title.
        title = row.xpath('.//*[contains(concat(" ",normalize-space(@class)," ")," title ")]//text()'
                          if base == ARXIV else './/text()')
        rank = 0
        if phrase:
            if phrase in clean(" ".join(title)).casefold():
                rank = 2
            elif phrase in clean(" ".join(row.itertext())).casefold():
                rank = 1
        for href in row.xpath('.//a/@href' if base == ARXIV else '@href'):
            url = base + href if href.startswith("/") else href
            if (base == ARXIV and ABS.fullmatch(url)) or (base == PUBMED and PMID.fullmatch(url)):
                key = canonical(url)
                found[key] = max(rank, found.get(key, 0))
    return sorted(found, key=found.get, reverse=True)[:16]


def article(raw, url):
    doc = html.fromstring(raw)
    def meta(*names):
        for name in names:
            vals = doc.xpath("//meta[@name=$key]/@content", key=name)
            if vals:
                return clean(vals[0])
        return ""
    topic = meta("citation_title")
    date = meta("citation_date", "citation_publication_date", "citation_online_date")
    year = re.search(r"\b(?:19|20)\d{2}\b", date)
    parts = doc.xpath('//blockquote[contains(@class,"abstract")]//text()' if ABS.fullmatch(url)
                      else '//div[@id="enc-abstract"]//p//text()')
    abstract = clean(" ".join(parts)).removeprefix("Abstract:").strip()
    if not topic or len(abstract) < 60:
        raise ValueError("missing_abstract")
    venue = meta("citation_conference_title", "citation_conference", "citation_journal_title",
                 "citation_book_title", "citation_journal_abbrev")
    return Article(canonical(url), topic[:300], abstract[:6500], int(year[0]) if year else 0, venue[:300])


def connection(url):
    """Use the host's configured HTTPS proxy, keeping credentials out of Chromium arguments."""
    proxy = getproxies().get("https")
    if not proxy or proxy_bypass(urlsplit(url).hostname):
        return {}
    parts = urlsplit(proxy if "://" in proxy else "http://" + proxy)
    if parts.scheme not in ("http", "https", "socks5") or not parts.hostname:
        raise ValueError("source_unavailable")
    config = dict(server=parts.scheme + "://" + parts.netloc.rsplit("@", 1)[-1])
    if parts.username:
        config.update(username=unquote(parts.username), password=unquote(parts.password or ""))
    return dict(proxy=config)


def access_error(status, location="", raw=""):
    if ("/sorry/" in location or re.search(
            r"""id=["'](?:captcha-form|gs_captcha_ccl|recaptcha)["']|<title[^>]*>[^<]*(?:captcha|人机验证|unusual traffic)""",
            raw, re.I)):
        return "source_verification"
    if status == 429:
        return "source_limited"
    if status in (401, 403):
        return "source_denied"
    return ""


def scholar_results(raw):
    """Public search records only. Snippets are not paper abstracts or full text."""
    doc = html.fromstring(raw)
    results = {}
    seen = set()
    for row in doc.xpath('//div[contains(concat(" ",normalize-space(@class)," ")," gs_ri ")]'):
        def part(css):
            return clean(" ".join(row.xpath(
                './/*[contains(concat(" ", normalize-space(@class), " "), $token)]//text()',
                token=" " + css + " ")))
        anchors = row.xpath('.//h3[contains(@class,"gs_rt")]/a')
        if not anchors:
            continue
        title = clean(anchors[0].text_content()).replace('"', '”')
        snippet = part("gs_rs")
        if not 3 <= len(title) <= 300 or len(snippet) < 12 or title.casefold() in seen:
            continue
        year = re.search(r"\b(?:19|20)\d{2}\b", part("gs_a"))
        url = canonical(SCHOLAR + quote_plus('"' + title + '"'))
        seen.add(title.casefold())
        results[url] = Article(url, title, snippet[:1000], int(year[0]) if year else 0, part("gs_a")[:300])
        if len(results) >= 16:
            break
    if not results:
        raise ValueError("no_results" if doc.xpath('//*[@id="gs_res_ccl_mid"]') else "source_format")
    return results


class Library:
    """Public research job. A temporary browser is only needed for human verification."""
    def __init__(self, *, visible=False):
        self.pw = self.browser = None
        self.records = {}
        self.visible = visible
        self.assist = None

    async def __aenter__(self):
        if not self.visible:
            return self
        from playwright.async_api import async_playwright
        self.pw = await async_playwright().start()
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"PATH", "TEMP", "TMP", "SYSTEMROOT", "WINDIR", "LOCALAPPDATA",
                                "PROGRAMFILES", "PROGRAMFILES(X86)", "USERPROFILE", "APPDATA"}}
        try:
            for channel in ("msedge", "chrome", None):
                try:
                    self.browser = await self.pw.chromium.launch(
                        headless=not self.visible, channel=channel, env=env, timeout=10000,
                        args=["--disable-background-networking"])
                    return self
                except Exception:
                    if channel is None:
                        raise ValueError("browser_unavailable") from None
        except BaseException:
            await self.pw.stop()
            raise

    async def __aexit__(self, *_):
        try:
            if self.browser:
                await self.browser.close()
        finally:
            if self.pw:
                await self.pw.stop()

    async def page(self, url):
        if not permitted(url):
            raise ValueError("invalid_source")
        # No script execution, browser profile, .netrc, redirect or shared cookie
        # jar. Use a short-lived connection with the system HTTPS proxy.
        def fetch():
            import requests
            with requests.Session() as session:
                session.trust_env = False
                if connection(url):
                    session.proxies["https"] = getproxies()["https"]
                try:
                    with session.get(url, allow_redirects=False, stream=True, timeout=(5, 10)) as res:
                        if res.status_code in (403, 429):
                            # A status code alone does not establish that there
                            # is a challenge a person can complete.
                            prefix = next(res.iter_content(65536), b"").decode("utf-8", "replace")
                            raise ValueError(access_error(res.status_code, raw=prefix))
                        if error := access_error(res.status_code, res.headers.get("location", "")):
                            raise ValueError(error)
                        if res.is_redirect or res.url != url:
                            raise ValueError("invalid_source")
                        if res.status_code != 200:
                            raise ValueError("source_unavailable" if res.status_code >= 500 else "source_denied")
                        if not res.headers.get("content-type", "").lower().startswith("text/html"):
                            raise ValueError("source_format")
                        body = bytearray()
                        for chunk in res.iter_content(65536):
                            body.extend(chunk)
                            if len(body) > 4_000_000:
                                raise ValueError("source_too_large")
                        return body.decode("utf-8", "replace")
                except requests.RequestException:
                    raise ValueError("source_unavailable") from None
        return await asyncio.to_thread(fetch)

    async def _verified_page(self, url):
        # A separate, temporary window opens only after a panel click. No mouse,
        # keyboard, personal cookies or model is involved in verification.
        if not permitted(url) or not self.assist:
            raise ValueError("invalid_source")
        async with Library(visible=True) as window:
            ctx = await window.browser.new_context(accept_downloads=False, service_workers="block",
                                                   **connection(url))
            try:
                tab = await ctx.new_page()
                await tab.goto(url, wait_until="domcontentloaded", timeout=14000)
                await self.assist("verifying", "source_verification")
                if tab.is_closed() or tab.url != url:
                    raise ValueError("source_changed")
                raw = await tab.content()
                if tab.url != url or len(raw) > 4_000_000:
                    raise ValueError("invalid_source")
                return raw
            finally:
                await ctx.close()

    async def lookup(self, url, *, interactive=False):
        """One automatic retry for transport failures only. Never retry a challenge blindly."""
        for attempt in range(3):
            try:
                raw = await self.page(url)
                if reason := access_error(200, raw=raw):
                    raise ValueError(reason)
                return raw
            except ValueError as exc:
                reason = str(exc)
                if reason == "source_unavailable" and not attempt:
                    await asyncio.sleep(.2)
                    continue
                if not interactive or not self.assist or attempt == 2:
                    raise
                if reason == "source_verification":
                    return await self.verify(url)
                if reason not in ("source_unavailable", "source_limited"):
                    raise
                await self.assist("retry", reason)

    async def verify(self, url):
        await self.assist("verification", "source_verification")
        raw = await self._verified_page(url)
        if challenge := access_error(200, raw=raw):
            raise ValueError(challenge)
        return raw

    async def resume_read(self, url, reason):
        """Called only after all concurrent readers have yielded their slots."""
        if not self.assist or not (ABS.fullmatch(url) or PMID.fullmatch(url)):
            raise ValueError(reason)
        if reason == "source_verification":
            self.records[url] = article(await self.verify(url), url)
        elif reason in ("source_unavailable", "source_limited"):
            await self.assist("retry", reason)
        else:
            raise ValueError(reason)

    async def search(self, subject, minimum, *, platform=""):
        if platform == "scholar":
            raw = await self.lookup(search.url_for(subject, platform), interactive=True)
            self.records = scholar_results(raw)
            return list(self.records)
        if platform not in ("", "arxiv", "pubmed"):
            raise ValueError("invalid_source")
        q = quote_plus(subject)
        urls, errors = [], []
        for key, base, path in [("arxiv", ARXIV, "/search/?query=" + q + "&searchtype=all"),
                                ("pubmed", PUBMED, "/?term=" + q)]:
            if platform and platform != key:
                continue
            try:
                urls.extend(links(await self.lookup(base+path, interactive=bool(platform)), base, subject))
            except Exception as exc:
                if platform:
                    raise
                errors.append(exc)
                continue
            if len(urls) >= minimum:
                break
        if not urls:
            if len(errors) == 2:
                raise errors[0]
            raise ValueError("no_results")
        return list(dict.fromkeys(urls))

    async def read(self, url):
        if url in self.records:
            return self.records[url]
        if url.startswith(SCHOLAR):
            raise ValueError("invalid_source")
        return article(await self.lookup(url), url)
