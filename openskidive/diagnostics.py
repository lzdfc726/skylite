"""Local Phase 3 speech diagnostics. Nothing here participates in routing."""
import re
import unicodedata

from .tasks import SENSITIVE


# Reject the whole ballot if even one channel suggests sensitive content. An
# incomplete lane can omit a leading "type", "password", etc. Never truncate
# a rejected string into a seemingly safe one.
_PRIVATE = re.compile(
    r"输入|写入|键入|粘贴|复制|剪贴板|口述|听写|口授|账号|帐号|登录|身份|住址|电话|手机|邮箱|地址|"
    r"文件|路径|搜索|搜一下|搜一搜|查询|秘钥|令牌|授权码|银行卡|"
    r"type|enter|paste|copy|clipboard|dictat|insert|write|search|email|address|"
    r"password|apikey|token|bearer|login|https?|www|sk-|[0-9]{5}|[a-z0-9_-]{20}", re.I)
_SHORT = re.compile(r"[a-zA-Z0-9\u3400-\u9fff ，。！？、,!?-]{1,96}")


def _permitted(text):
    if not isinstance(text, str) or not _SHORT.fullmatch(text):
        return False
    key = re.sub(r"[\s,.!?、]", "", unicodedata.normalize("NFKC", text))
    return not SENSITIVE.search(key) and not _PRIVATE.search(key)


def record_text(trace, *, heard=None, lanes=None):
    """Only invoked for explicit, per-session diagnostic recording."""
    if trace.get("text_withheld"):
        return
    values = [heard] if heard is not None else list(lanes.values())
    if any(not _permitted(text) for text in values):
        trace.pop("heard", None)
        trace.pop("asr_finals", None)
        trace["text_withheld"] = True
    elif heard is not None:
        trace["heard"] = heard
    elif lanes:
        trace["asr_finals"] = lanes
