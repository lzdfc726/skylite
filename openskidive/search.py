"""Local search policy. A provider URL is built from a template, never from model text."""
from dataclasses import dataclass
import os
import re
from urllib.parse import parse_qs, quote_plus, urlsplit


@dataclass(frozen=True)
class Provider:
    aliases: tuple[str, ...]
    hosts: tuple[str, ...]
    endpoint: str
    parameter: str = "q"
    site: bool = False


PROVIDERS = {
    "scholar": Provider(("谷歌学术", "谷歌学术搜索", "google scholar", "googlescholar", "scholar.google.com"),
                        ("scholar.google.com",), "https://scholar.google.com/scholar?q=", site=True),
    "arxiv": Provider(("arxiv", "arxiv.org"), ("arxiv.org",), "https://arxiv.org/search/?query=", "query", True),
    "pubmed": Provider(("pubmed", "pubmed.ncbi.nlm.nih.gov"), ("pubmed.ncbi.nlm.nih.gov",),
                       "https://pubmed.ncbi.nlm.nih.gov/?term=", "term", True),
    "google": Provider(("google", "谷歌"), ("google.com", "google.com.hk", "google.co.uk",
                         "google.co.jp", "google.com.sg"), "https://www.google.com/search?q="),
    "bing": Provider(("bing", "必应"), ("bing.com", "cn.bing.com"), "https://www.bing.com/search?q="),
    "baidu": Provider(("baidu", "百度"), ("baidu.com",), "https://www.baidu.com/s?wd=", "wd"),
    "duckduckgo": Provider(("duckduckgo", "鸭鸭搜"), ("duckduckgo.com",), "https://duckduckgo.com/?q="),
    "zhihu": Provider(("zhihu", "知乎"), ("zhihu.com",), "https://www.zhihu.com/search?type=content&q=", site=True),
    "bilibili": Provider(("b站", "bilibili", "哔哩哔哩"), ("bilibili.com", "search.bilibili.com"),
                         "https://search.bilibili.com/all?keyword=", "keyword", True),
}
ALIASES = {alias: key for key, provider in PROVIDERS.items() for alias in provider.aliases}
NAMES = "|".join(re.escape(s) for s in sorted(ALIASES, key=len, reverse=True))
_ZH = re.compile(
    rf"(?:请)?(?:帮我|给我|我想)?(?:打开浏览器\s*[,，]?\s*(?:并|再)?)?(?:打开|进入|用|使用|在|通过|去)?\s*"
    rf"(?P<where>{NAMES}|当前页面|当前网页|本页|页面内|页内|本站|站内|这个网站|当前网站|网页内)"
    r"\s*(?:搜索引擎|网站|首页)?(?:里面|上面|里|上|中|内)?\s*[,，]?\s*(?:并|再)?(?:搜索|搜一下|搜一搜|搜|查找)\s*(?P<query>.+)", re.I)
_EN = re.compile(rf"(?:open\s+)?(?P<where>{NAMES})\s*,?\s+(?:and\s+)?search(?: for)?\s+(?P<query>.+)", re.I)
_EN_ON = re.compile(rf"search(?: for)?\s+(?P<query>.+?)\s+(?:on|using|with)\s+(?P<where>{NAMES})", re.I)
_EN_HERE = re.compile(r"(?:search|find on) (?:the |this |current )?(?P<where>page|site)(?: for)? (?P<query>.+)", re.I)
_DOMAIN = re.compile(r"(?:请)?(?:帮我)?在\s*(?P<where>[a-z0-9.-]+\.[a-z]{2,24})\s*"
                     r"(?:上|里|内)?(?:搜索|搜一下|搜)\s*(?P<query>.+)", re.I)


def targeted(text):
    """Return a locally inferred scope and preserve the original case of the query."""
    for pattern in (_ZH, _EN, _EN_ON, _EN_HERE, _DOMAIN):
        match = pattern.fullmatch(text.strip(" 。,，.！!?？"))
        if match:
            scope = match["where"].casefold()
            if pattern is _DOMAIN:
                return scope.removeprefix("www."), match["query"].strip()
            return ALIASES.get(scope, "page" if "页" in scope or scope == "page" else "site"), match["query"].strip()
    return None


def host(url):
    try:
        page = urlsplit(url or "")
        if page.scheme == "https" and page.hostname and page.netloc.lower() == page.hostname:
            return page.hostname.removeprefix("www.")
    except ValueError:
        pass
    return ""


def provider_for(domain):
    return next((key for key, item in PROVIDERS.items() if domain in item.hosts), "")


def default_engine():
    choice = os.getenv("OPENSKIDIVE_SEARCH_ENGINE", "bing").strip().casefold()
    choice = ALIASES.get(choice)
    if not choice or PROVIDERS[choice].site:
        raise ValueError("invalid_search_engine")
    return choice


def url_for(query, engine):
    from .tasks import literal
    if engine not in PROVIDERS:
        raise ValueError("invalid_search_engine")
    return PROVIDERS[engine].endpoint + quote_plus(literal(query))


def validated_url(url):
    """The launch boundary accepts the exact canonical template and no extra parameters."""
    from .tasks import website
    parsed = urlsplit(url)
    if not parsed.query:
        return website(url) == url
    engine = provider_for(host(url))
    if not engine:
        return False
    terms = parse_qs(parsed.query).get(PROVIDERS[engine].parameter, [])
    return len(terms) == 1 and url_for(terms[0], engine) == url


@dataclass(frozen=True)
class Plan:
    engine: str
    source: str
    address: str = ""  # local only, used to reject a change of tab before input


def plan(goal, query, address="", previous="", *, same_task=False):
    from .tasks import EXPLICIT
    explicit = targeted(EXPLICIT.sub("", goal))
    if explicit and explicit[1] != query:
        raise ValueError("action_mismatch")
    scope = explicit[0] if explicit else ""
    if scope in PROVIDERS:
        return Plan(scope, "explicit")
    domain = host(address)
    current = provider_for(domain)
    if "." in scope:
        if domain != scope:
            raise ValueError("target_changed")
        scope = "site"
    if scope == "page":
        if not domain:
            raise ValueError("browser_required")
        return Plan("page", "explicit", address)
    if scope == "site":
        if not domain:
            raise ValueError("browser_required")
        return Plan(current or "site", "explicit", address)
    if previous and same_task and domain and domain != previous and not (
            current and provider_for(previous) == current):
        raise ValueError("target_changed")
    if current:
        return Plan(current, "foreground", address)
    if previous and not domain and not address:
        # A verified previous step in the same command can supply an engine.
        # A previous utterance alone never authorizes submitting to a hidden tab.
        if same_task and provider_for(previous):
            return Plan(provider_for(previous), "previous_step")
        raise ValueError("search_context_lost")
    if same_task and domain and previous == domain:
        return Plan("site", "previous_step", address)
    return Plan(default_engine(), "default")
