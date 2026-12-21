"""100 labelled utterances. No model, network, desktop or microphone needed."""
import pytest

from openskidive import tasks, workflow
from openskidive.intent_plan import inquiry
from openskidive.routing import route, parse_commands
from openskidive.speech import classify
from test_phase12 import catalog


@pytest.mark.parametrize("text,query", [
    ("帮我找自然语言处理的论文", "自然语言处理的论文"),
    ("请帮我找一下机器学习的论文。", "机器学习的论文"),
    ("给我找关于语音识别的论文", "语音识别的论文"),
    ("帮我找找视觉定位的文献", "视觉定位的文献"),
    ("找一找多模态的研究报告", "多模态的研究报告"),
    ("替我找一些量子计算论文", "量子计算论文"),
    ("在网上找自动驾驶的综述", "自动驾驶的综述"),
    ("上网找数字信号处理的期刊文章", "数字信号处理的期刊文章"),
    ("帮我找有关机器人规划的技术报告", "机器人规划的技术报告"),
    ("找几篇推荐系统的学术文章", "推荐系统的学术文章"),
    ("Find papers on NLP", "papers on NLP"),
    ("please look for articles about Voice Control", "articles about Voice Control"),
])
def test_topic(text, query):
    assert classify(text) != "blocked"
    assert workflow.discovery(text) == workflow.Brief(query)
    assert tasks.shortcut("搜索"+query) == ("web_search", {"query": query})


@pytest.mark.parametrize("text,n", [
    ("帮我找三篇关于语音识别的论文，对比它们的方法", 3),
    ("帮我找两篇语音识别的论文并总结它们的创新点", 2),
    ("找出三篇关于NLP的论文对比它们的方法", 3),
    ("找一篇大模型论文", 1),
    ("找2篇中文分词论文，然后比较结果", 2),
    ("给我找四篇自然语言处理的论文，分析一下", 4),
    ("找五篇图像生成论文", 5),
    ("搜索三篇关于强化学习的论文，并且比较它们", 3),
    ("找三份机器视觉研究报告", 3),
    ("帮我找一篇关于大模型的综述，归纳结论", 1),
    ("帮我找二篇机器人手术的文献", 2),
    ("找大模型论文，比较它们的实验", 2),
    ("找多模态的论文并总结", 1),
    ("请帮我搜一搜三篇机器翻译的论文", 3),
    ("Find two papers on speech recognition and compare the methods", 2),
    ("Find three articles about translation", 3),
    ("Look for 4 studies on robotics", 4),
    ("please find one research report on logistics", 1),
])
def test_research(text, n):
    parse_commands(text)
    brief = workflow.discovery(text)
    assert brief and brief.count == n and brief.query in text
    if not text.isascii():
        for variant in ("嗯，" + text, "麻烦" + text, text + "，", text.replace("篇", "篇 ")):
            assert workflow.discovery(variant) == brief, variant
    work = workflow.Run.start(text, brief)
    assert len(work.plan) == n + 2 and work.done == 0
    assert work.actions(None, True) == ("stop", "web_search")


@pytest.mark.parametrize("text", [
    "帮我找人工智能资料，然后分析前沿进展", "帮我分析数据，然后整理成表格",
    "比较这两个产品的性能", "任务模式 先查看报价然后对比价格",
    "总结当前页面的内容并比较两个方案", "分别对比两组实验结果",
    "请分析这份文档然后标记风险", "分析这个页面并汇总关键点",
    "Compare these two reports", "Analyze the chart then summarize the results",
])
def test_preserve_goal(text):
    assert workflow.keep_together(text, parse_commands(text))


@pytest.mark.parametrize("text", [
    "找我的论文", "帮我找桌面上的文献", "找本地文件夹的论文", "找这篇论文",
    "找我收藏的技术报告", "找论文", "找六篇关于翻译的论文", "帮我找三篇论文，然后发给同事",
    "Find my saved papers", "Find two papers on my desktop",
])
def test_not_authorized_for_topic_shortcut(text):
    assert not workflow.discovery(text)


@pytest.mark.parametrize("text", [
    "不要帮我找自然语言处理的论文", "别打开计算器", "帮我找语音识别的论文，算了",
    "不用找三篇机器学习论文", "禁止搜索论文", "别搜索语音识别的论文",
    "别打开 Word", "取消搜索自然语言处理的论文", "不要点击这个按钮", "不要输入密码",
])
def test_negation(text):
    with pytest.raises(ValueError):
        parse_commands(text)


@pytest.mark.parametrize("text,action", [
    ("打开浏览器", "open_application"), ("打开2048", "open_site"), ("打开记事本", "open_application"),
    ("打开计算器", "open_application"), ("输入 Hello World", "type_text"),
    ("后退", "browser_history"), ("向下滚动一格", "scroll"), ("向上滚动一格", "scroll"),
    ("搜索港股", "web_search"), ("Open the browser", "open_application"),
])
def test_local(text, action):
    assert not workflow.discovery(text)
    goal, = parse_commands(text)
    owner, proposal = route(goal, None, "t", (), catalog=catalog())
    assert owner == "local" and proposal.name == action


@pytest.mark.parametrize("text", [
    "搜索谷歌股票", "帮我搜索最近关于 RSS 的论文。", "搜索上海的天气", "查找今天的比赛结果",
    "查询深圳的房价", "搜索相机使用手册", "搜索谷歌的股票", "打开浏览器搜索某公司的财报",
    "Look up Luna prices", "Search for Vega owner's manual",
])
def test_lookup_criteria_still_required(text):
    assert inquiry(text)[0]
    brief = workflow.discovery(text)
    assert not (brief and brief.count)


@pytest.mark.parametrize("text,key", [
    ("向上", "up"), ("向下", "down"), ("向左", "left"), ("向右", "right"),
    ("往左", "left"), ("往下", "down"), ("往右", "right"), ("往上", "up"),
    ("按左方向键", "left"), ("按右方向键", "right"),
])
def test_realtime(text, key):
    goal, = parse_commands(text)
    assert not workflow.needs_manager(text)
    owner, proposal = route(goal, None, "t", ())
    assert owner == "local" and proposal.args["key"] == key


@pytest.mark.parametrize("goal,query,ok", [
    ("帮我找三篇关于语音识别的论文，对比它们的方法", "语音识别 论文", True),
    ("帮我找自然语言处理的论文", "自然语言处理 论文", True),
    ("帮我找自动驾驶相关的论文", "自动驾驶相关论文", True),
    ("找语音 识别 的论文", "语音识别论文", True),
    ("请查找中文分词论文", "中文分词论文", True),
    ("找三篇语音识别论文", "自然语言处理论文", False),
    ("帮我找语音识别的论文", "论文 语音识别", False),
    ("搜索“人工智能的文献”", "人工智能 文献", False),
    ("找文字识别的文献", "文字识别 论文", False),
    ("搜索 API Key", "API Key", False),
])
def test_grounding(goal, query, ok):
    assert tasks.search_span(goal, query) == ok
