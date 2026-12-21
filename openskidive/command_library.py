"""First-run voice vocabulary. Only complete utterances can expand into commands.

Seeds describe how to ask the regular router for an operation. They never hold
coordinates, handles, user transcripts, tool arguments or a successful receipt.
"""
from dataclasses import dataclass
from types import MappingProxyType
import re
import unicodedata


@dataclass(frozen=True)
class Entry:
    scope: str
    kind: str
    command: str
    aliases: tuple[str, ...]


def _key(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip(" 。.!！")
    # Keep English word boundaries. Spaces inserted next to Chinese by ASR
    # are insignificant in these fixed phrases, never in user-provided data.
    return re.sub(r"(?<=[一-鿿])\s+|\s+(?=[一-鿿])", "", " ".join(text.split()))


_SITES = (
    ("2048", "二零四八", "2048"), ("OpenReview", "Open Review", "OpenReview"),
    ("GitHub", "Git Hub", "GitHub"), ("Google", "谷歌", "谷歌"),
    ("Bing", "必应", "必应"), ("百度", "Baidu", "百度"),
    ("arXiv", "arxiv", "arxiv.org"), ("ACL Anthology", "ACL 论文库", "aclanthology.org"),
    ("Google Scholar", "谷歌学术", "scholar.google.com"),
    ("知乎", "Zhihu", "www.zhihu.com"), ("哔哩哔哩", "B站", "www.bilibili.com"),
)


def site_command(target):
    """Resolve a locally validated website intent from the same directory as the voice shortcuts."""
    key = _key(target)
    for name, spoken, dest in _SITES:
        if key in (_key(name), _key(spoken)):
            return "打开 " + dest


def _seeds():
    for zh, en in (("左", "left"), ("右", "right"), ("上", "up"), ("下", "down")):
        # Whole phrases only. A matching prefix of a repeat, a correction,
        # or a scroll must never authorize the first key on its own.
        moves = tuple(prefix + zh + tail for prefix in ("向", "往", "朝")
                      for tail in ("走", "走一步", "走一下", "边", "边走", "移", "移动",
                                   "移一下", "移动一下", "移一格", "移动一格", "挪一格"))
        yield Entry("board", "direction", "向"+zh, (
            zh, "往"+zh, "朝"+zh, en, *moves, zh+"移一格", "往"+zh+"边滑",
            "move "+en, "go "+en, "swipe "+en, "one step "+en))
        yield Entry("board", "repeat", "向"+zh+"两次", (
            "往"+zh+"走两步", "连续向"+zh+"两次", "向"+zh+"移动两次", "move "+en+" twice"))
    yield Entry("board", "play", "玩2048", ("帮我玩2048", "自动玩2048", "play 2048"))

    for cmd, aliases in (
        ("后退", ("返回上一页", "回到上一页", "回刚才那个网页", "退回上一屏网页", "网页往回退",
                  "帮我回上一个网页", "go back", "back one page", "take me back one page")),
        ("前进", ("浏览器前进", "网页往前进", "前进到下一个网页", "浏览器往前走一步",
                  "go forward", "forward one page", "take me forward one page")),
        ("向上滚动一格", ("往上滑一点", "往上滚一点点", "网页往上挪一点", "scroll up a little")),
        ("向下滚动一格", ("往下滑一点", "往下滚一点点", "网页往下挪一点", "scroll down a little")),
        ("向上翻一页", ("往上翻一屏", "往上翻一整页", "page up", "one page up")),
        ("向下翻一页", ("往下翻一屏", "往下翻一整页", "page down", "one page down")),
        ("回到顶部", ("回页首", "回到网页最上面", "滚到最上面", "go to the top", "top of the page")),
        ("滚动到底部", ("到页尾", "翻到网页最下面", "滚到最下面", "go to the bottom", "bottom of the page")),
        ("按 Ctrl+L", ("定位到地址栏", "选中浏览器地址栏", "focus the address bar")),
        ("按 Ctrl+F", ("打开页内查找", "打开网页查找框", "open find on page")),
    ):
        yield Entry("browser", "navigation", cmd, aliases)
    for cn, en in (("上一个", "previous"), ("下一个", "next"), ("第一个", "first"),
                   ("第二个", "second"), ("第三个", "third"), ("最后一个", "last")):
        yield Entry("browser", "tab", "切到"+cn+"标签页", (
            cn+"标签页", "换到"+cn+"标签", "跳到"+cn+"选项卡", "切到"+cn+"页签",
            en+" tab", "switch to the "+en+" tab"))

    # Opening a site, selecting an existing tab and clicking a visible link
    # have different preconditions. Never fall through from one to another.
    for name, spoken, dest in _SITES:
        yield Entry("any", "site", "打开 "+dest, (
            "打开"+name+"网站", "访问"+name+"首页", "带我去"+name, "打开"+spoken+"网站",
            "打开"+spoken+"首页", "go to "+name, "visit "+name))
        yield Entry("any", "switch", "切到 "+name, (
            "切到"+spoken, "切回"+name, "帮我切到"+spoken, "回到已经打开的"+name,
            "切换到"+spoken, "switch to "+name, "switch back to "+name))
    for name, dest in (("知乎", "www.zhihu.com"), ("B站", "www.bilibili.com"),
                       ("谷歌学术", "scholar.google.com"), ("谷歌", "谷歌"),
                       ("GitHub", "GitHub"), ("OpenReview", "OpenReview")):
        yield Entry("web", "site", "打开 "+dest, (
            "打开"+name, "我想看看"+name, "我想打开"+name, "去"+name+"看看", "帮我看看"+name+"首页"))

    for label, aliases in (
        ("Notifications", ("看看我的 notification", "看看我的 notifications", "点一下通知铃铛",
                           "打开 notifications 面板", "show my notifications", "check my notifications")),
        ("Messages", ("看看我的 messages", "打开 messages 面板", "show my messages")),
        ("Profile", ("看看我的 profile", "点一下 profile 入口", "show my profile")),
        ("Settings", ("点开 settings 菜单", "打开页面上的 settings", "click the settings button")),
        ("Search", ("点 search 按钮", "点击 search 按钮", "click the search button")),
        ("OpenReview.net", ("点击 openreview\\.net", "点一下 OpenReview.net 链接", "click the OpenReview.net link")),
        ("PDF", ("点开 PDF 链接", "点击论文的 PDF 按钮", "click the PDF link")),
        ("Abstract", ("点一下 Abstract 按钮", "展开 Abstract", "click the abstract button")),
        ("Reviews", ("点开 Reviews 标签", "查看页面上的 Reviews", "click the reviews tab")),
        ("Tasks", ("点开 Tasks 标签", "看看我的 tasks", "click the tasks tab")),
        ("Issues", ("点开 Issues 标签", "点击 Issues 选项卡", "click the issues tab")),
        ("Pull requests", ("点开 pull requests 标签", "click the pull requests tab")),
    ):
        yield Entry("web", "control", "点击 "+label, aliases+("click "+label,))
    for label in ("通知", "消息", "收藏", "关注"):
        yield Entry("web", "control", "查看我的"+label, (
            "看看我的"+label, "我想看一下我的"+label, "打开我的"+label))

    for name, alt in (
        ("浏览器", "browser"), ("记事本", "Notepad"), ("计算器", "Calculator"),
        ("VS Code", "Visual Studio Code"), ("Word", "Microsoft Word"),
        ("Excel", "Microsoft Excel"), ("PowerPoint", "PPT"), ("Chrome", "谷歌浏览器"),
        ("Edge", "Microsoft Edge"), ("Firefox", "火狐浏览器"), ("微信", "WeChat"),
        ("腾讯会议", "Tencent Meeting"), ("飞书", "Feishu"), ("钉钉", "DingTalk"),
    ):
        yield Entry("any", "application", "打开"+name, (
            "启动"+name, "帮我打开"+name, "调出"+name, "把"+name+"打开",
            "帮我启动"+alt, "open "+alt, "launch "+alt))
    for name, alt in (("记事本", "Notepad"), ("计算器", "Calculator"), ("Word", "Word"),
                      ("VS Code", "VS Code"), ("Excel", "Excel"), ("Chrome", "Chrome")):
        yield Entry("any", "switch", "切到"+name+"窗口", (
            "切到"+name, "回到"+name+"窗口", "切回"+name, "把"+name+"切到前台", "switch to "+alt))
        for op, verb in (("最大化", "maximize"), ("最小化", "minimize"),
                         ("还原", "restore"), ("关闭", "close")):
            yield Entry("any", "window", op+name, (
                "把"+name+"窗口"+op, "帮我"+op+name+"窗口", verb+" the "+alt+" window"))

    for cmd, aliases in (
        ("全选", ("选中全部内容", "全选当前内容", "select all", "select everything")),
        ("复制选中内容", ("复制选中的内容", "把选中的内容复制到剪贴板", "copy selection", "copy selected text")),
        ("按 Tab 键", ("按一下 Tab", "按一次制表键", "press tab")),
        ("按 Shift+Tab", ("按一下 Shift Tab", "按住 Shift 按一下 Tab", "press shift tab")),
        ("按空格键", ("按一下空格", "按一次空格键", "press space", "press the space bar")),
    ):
        yield Entry("any", "keyboard", cmd, aliases)
    for name in ("File", "Edit", "View", "Terminal", "Help"):
        yield Entry("desktop", "menu", "点击 "+name, (
            "点开"+name+"菜单", "点击"+name+"菜单", "open the "+name+" menu"))
    for zh, en in (("开始", "Home"), ("插入", "Insert"), ("布局", "Layout"), ("设计", "Design"),
                   ("引用", "References"), ("审阅", "Review"), ("视图", "View")):
        yield Entry("word", "ribbon", "点击"+zh, (
            "点击"+zh+"选项卡", "打开"+zh+"功能区", "切到"+zh+"功能区", "切换到"+zh+"选项卡",
            "show the "+en+" ribbon", "switch to the "+en+" tab"))
    yield Entry("any", "document", "打开最近的文档", (
        "打开刚才的文档", "打开最新的 Word 文档", "open my latest Word document"))
    yield Entry("any", "document", "打开选中的文档", (
        "打开我选中的文档", "打开选中的 Word 文档", "open the selected Word document"))
    yield Entry("web", "paper", "总结这篇论文", (
        "这篇论文讲了什么", "概括这篇论文的内容", "summarize this paper"))
    yield Entry("web", "paper", "复制这篇论文的摘要到 Word 文档", (
        "把这篇论文的摘要复制到 Word", "copy this paper's abstract to Word"))


# Variable operands stay with their existing parsers. These are sample
# utterances for discovery and testing, never substitutions into user text.
EXAMPLES = {
    "search": ("用谷歌搜索港股", "打开谷歌搜索港股", "用必应搜索天气", "用百度搜索高铁时刻表",
               "在知乎搜索语音转写", "在当前页面查找实验结果", "search for attention on Google"),
    "calculate": ("用计算器计算一加一", "用计算器计算十二乘以八"),
    "input": ("输入 Hello World", "输入会议号 001234", "打开 Word 文档输入一二三四五"),
    "sequence": ("打开浏览器然后打开2048", "后退然后向下滚动两格", "打开计算器然后计算一加一"),
}


def _build():
    index = {}
    entries = []
    for item in _seeds():
        # Collapse spelling variants within a single entry only.
        seen = {_key(item.command)}
        aliases = []
        for text in item.aliases:
            normalized = _key(text)
            if normalized not in seen:
                seen.add(normalized)
                aliases.append(text)
        entry = Entry(item.scope, item.kind, item.command, tuple(aliases))
        for text in (item.command, *aliases):
            key = item.scope, _key(text)
            if key in index:
                raise ValueError(f"ambiguous built-in command: {key}")
            index[key] = entry
        entries.append(entry)
    return tuple(entries), MappingProxyType(index)


ENTRIES, _INDEX = _build()


def lookup(text, *, board=False, web=False, word=False, desktop=False):
    """Return one exact, scoped hint. Do not apply a substring or fuzzy match."""
    if not text or len(text) > 120:
        return None
    key = _key(text)
    if board or web:
        item = _INDEX.get(("board" if board else "web", key)) or _INDEX.get(("browser", key))
    elif word or desktop:
        item = (_INDEX.get(("word", key)) if word else None) or _INDEX.get(("desktop", key))
    else:
        item = None
    return item or _INDEX.get(("any", key))
