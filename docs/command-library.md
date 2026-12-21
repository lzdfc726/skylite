# Phase 1+2 语音口令速查

本地库包含 **814 种不同说法**，对应 **128 条标准口令**。按使用场景分为 134 组，同一句话出现在多个场景只计一次。另有 15 句带参数的示例。

重新启动新版语音助手后即可使用。可以从下面几组开始试。

| 我想做的事 | 可以直接说 | 需要的条件 |
| --- | --- | --- |
| 玩 2048 | 打开二零四八网站 → 往左走一步 → 连续向下两次 | 分句说，等棋盘出现后再报方向 |
| 找回网页 | 帮我切到 Open Review | 已有匹配的窗口或标签页 |
| 查看通知 | 看看我的 notification | 当前页面能定位到对应控件 |
| 打开知乎 | 带我去知乎 | 有可用浏览器 |
| 用 Google 搜索 | 用谷歌搜索港股 | 搜索词可以替换 |
| 操作计算器 | 把计算器打开 → 计算一加一 | 分句说，等计算器到前台 |
| 操作文档 | 打开插入功能区 | Word 或 WPS 文字在前台 |

“打开 OpenReview”访问网站，“切到 OpenReview”查找已有页面，“点击 OpenReview.net”查找当前页的控件。后两种操作需要能找到对应目标。

## 可替换内容的示例

搜索词、数字、输入内容和多步任务沿用原有解析逻辑。下面的例句不会替换你实际说出的内容。

### 指定搜索引擎、站内搜索或页内查找

- 用谷歌搜索港股
- 打开谷歌搜索港股
- 用必应搜索天气
- 用百度搜索高铁时刻表
- 在知乎搜索语音转写
- 在当前页面查找实验结果
- search for attention on Google

### 计算器

- 用计算器计算一加一
- 用计算器计算十二乘以八

### 输入与听写

- 输入 Hello World
- 输入会议号 001234
- 打开 Word 文档输入一二三四五

### 多步任务

- 打开浏览器然后打开2048
- 后退然后向下滚动两格
- 打开计算器然后计算一加一

## 使用范围

- 固定说法按整句匹配，兼容英文大小写、常见句末标点和中文旁的空格。未命中时仍可使用原有解析器和模型。
- 具体应用取决于本机安装情况。网页和桌面控件在执行时查找，仍需满足原有的窗口、焦点和权限检查。自动玩游戏、论文总结等任务可能需要调用模型。
- 库中只保存预设口令和适用场景。没有保存用户录音、个人屏幕截图或固定点击坐标。
- 下表由 [本地口令库](../openskidive/command_library.py) 生成，第一列也可以直接说。

## 2048 游戏页面

### 单步移动

| 标准口令 | 其他说法 |
| --- | --- |
| 向左 | 左、往左、left、往左走、往左走一步、向左移动一格、往左挪一格、左移一格、朝左边走、往左边滑、move left、go left、swipe left、one step left |
| 向右 | 右、往右、right、往右走、往右走一步、向右移动一格、往右挪一格、右移一格、朝右边走、往右边滑、move right、go right、swipe right、one step right |
| 向上 | 上、往上、up、往上走、往上走一步、向上移动一格、往上挪一格、上移一格、朝上边走、往上边滑、move up、go up、swipe up、one step up |
| 向下 | 下、往下、down、往下走、往下走一步、向下移动一格、往下挪一格、下移一格、朝下边走、往下边滑、move down、go down、swipe down、one step down |

### 连续移动

| 标准口令 | 其他说法 |
| --- | --- |
| 向左两次 | 往左走两步、连续向左两次、向左移动两次、move left twice |
| 向右两次 | 往右走两步、连续向右两次、向右移动两次、move right twice |
| 向上两次 | 往上走两步、连续向上两次、向上移动两次、move up twice |
| 向下两次 | 往下走两步、连续向下两次、向下移动两次、move down twice |

### 自动玩游戏

| 标准口令 | 其他说法 |
| --- | --- |
| 玩2048 | 帮我玩2048、自动玩2048、play 2048 |

## 普通网页

### 打开网站

| 标准口令 | 其他说法 |
| --- | --- |
| 打开 www.zhihu.com | 打开知乎、我想看看知乎、我想打开知乎、去知乎看看、帮我看看知乎首页 |
| 打开 www.bilibili.com | 打开B站、我想看看B站、我想打开B站、去B站看看、帮我看看B站首页 |
| 打开 scholar.google.com | 打开谷歌学术、我想看看谷歌学术、我想打开谷歌学术、去谷歌学术看看、帮我看看谷歌学术首页 |
| 打开 谷歌 | 我想看看谷歌、我想打开谷歌、去谷歌看看、帮我看看谷歌首页 |
| 打开 GitHub | 我想看看GitHub、我想打开GitHub、去GitHub看看、帮我看看GitHub首页 |
| 打开 OpenReview | 我想看看OpenReview、我想打开OpenReview、去OpenReview看看、帮我看看OpenReview首页 |

### 查找当前页面上的控件

| 标准口令 | 其他说法 |
| --- | --- |
| 点击 Notifications | 看看我的 notification、看看我的 notifications、点一下通知铃铛、打开 notifications 面板、show my notifications、check my notifications、click Notifications |
| 点击 Messages | 看看我的 messages、打开 messages 面板、show my messages、click Messages |
| 点击 Profile | 看看我的 profile、点一下 profile 入口、show my profile、click Profile |
| 点击 Settings | 点开 settings 菜单、打开页面上的 settings、click the settings button、click Settings |
| 点击 Search | 点 search 按钮、点击 search 按钮、click the search button、click Search |
| 点击 OpenReview.net | 点击 openreview\\.net、点一下 OpenReview.net 链接、click the OpenReview.net link、click OpenReview.net |
| 点击 PDF | 点开 PDF 链接、点击论文的 PDF 按钮、click the PDF link、click PDF |
| 点击 Abstract | 点一下 Abstract 按钮、展开 Abstract、click the abstract button、click Abstract |
| 点击 Reviews | 点开 Reviews 标签、查看页面上的 Reviews、click the reviews tab、click Reviews |
| 点击 Tasks | 点开 Tasks 标签、看看我的 tasks、click the tasks tab、click Tasks |
| 点击 Issues | 点开 Issues 标签、点击 Issues 选项卡、click the issues tab、click Issues |
| 点击 Pull requests | 点开 pull requests 标签、click the pull requests tab、click Pull requests |
| 查看我的通知 | 看看我的通知、我想看一下我的通知、打开我的通知 |
| 查看我的消息 | 看看我的消息、我想看一下我的消息、打开我的消息 |
| 查看我的收藏 | 看看我的收藏、我想看一下我的收藏、打开我的收藏 |
| 查看我的关注 | 看看我的关注、我想看一下我的关注、打开我的关注 |

### 论文阅读与摘录

| 标准口令 | 其他说法 |
| --- | --- |
| 总结这篇论文 | 这篇论文讲了什么、概括这篇论文的内容、summarize this paper |
| 复制这篇论文的摘要到 Word 文档 | 把这篇论文的摘要复制到 Word、copy this paper's abstract to Word |

## 浏览器（含 2048）

### 导航、滚动与查找

| 标准口令 | 其他说法 |
| --- | --- |
| 后退 | 返回上一页、回到上一页、回刚才那个网页、退回上一屏网页、网页往回退、帮我回上一个网页、go back、back one page、take me back one page |
| 前进 | 浏览器前进、网页往前进、前进到下一个网页、浏览器往前走一步、go forward、forward one page、take me forward one page |
| 向上滚动一格 | 往上滑一点、往上滚一点点、网页往上挪一点、scroll up a little |
| 向下滚动一格 | 往下滑一点、往下滚一点点、网页往下挪一点、scroll down a little |
| 向上翻一页 | 往上翻一屏、往上翻一整页、page up、one page up |
| 向下翻一页 | 往下翻一屏、往下翻一整页、page down、one page down |
| 回到顶部 | 回页首、回到网页最上面、滚到最上面、go to the top、top of the page |
| 滚动到底部 | 到页尾、翻到网页最下面、滚到最下面、go to the bottom、bottom of the page |
| 按 Ctrl+L | 定位到地址栏、选中浏览器地址栏、focus the address bar |
| 按 Ctrl+F | 打开页内查找、打开网页查找框、open find on page |

### 切标签页

| 标准口令 | 其他说法 |
| --- | --- |
| 切到上一个标签页 | 上一个标签页、换到上一个标签、跳到上一个选项卡、切到上一个页签、previous tab、switch to the previous tab |
| 切到下一个标签页 | 下一个标签页、换到下一个标签、跳到下一个选项卡、切到下一个页签、next tab、switch to the next tab |
| 切到第一个标签页 | 第一个标签页、换到第一个标签、跳到第一个选项卡、切到第一个页签、first tab、switch to the first tab |
| 切到第二个标签页 | 第二个标签页、换到第二个标签、跳到第二个选项卡、切到第二个页签、second tab、switch to the second tab |
| 切到第三个标签页 | 第三个标签页、换到第三个标签、跳到第三个选项卡、切到第三个页签、third tab、switch to the third tab |
| 切到最后一个标签页 | 最后一个标签页、换到最后一个标签、跳到最后一个选项卡、切到最后一个页签、last tab、switch to the last tab |

## 桌面应用

### 菜单

| 标准口令 | 其他说法 |
| --- | --- |
| 点击 File | 点开File菜单、点击File菜单、open the File menu |
| 点击 Edit | 点开Edit菜单、点击Edit菜单、open the Edit menu |
| 点击 View | 点开View菜单、点击View菜单、open the View menu |
| 点击 Terminal | 点开Terminal菜单、点击Terminal菜单、open the Terminal menu |
| 点击 Help | 点开Help菜单、点击Help菜单、open the Help menu |

## Word 和 WPS 文字

### 功能区

| 标准口令 | 其他说法 |
| --- | --- |
| 点击开始 | 点击开始选项卡、打开开始功能区、切到开始功能区、切换到开始选项卡、show the Home ribbon、switch to the Home tab |
| 点击插入 | 点击插入选项卡、打开插入功能区、切到插入功能区、切换到插入选项卡、show the Insert ribbon、switch to the Insert tab |
| 点击布局 | 点击布局选项卡、打开布局功能区、切到布局功能区、切换到布局选项卡、show the Layout ribbon、switch to the Layout tab |
| 点击设计 | 点击设计选项卡、打开设计功能区、切到设计功能区、切换到设计选项卡、show the Design ribbon、switch to the Design tab |
| 点击引用 | 点击引用选项卡、打开引用功能区、切到引用功能区、切换到引用选项卡、show the References ribbon、switch to the References tab |
| 点击审阅 | 点击审阅选项卡、打开审阅功能区、切到审阅功能区、切换到审阅选项卡、show the Review ribbon、switch to the Review tab |
| 点击视图 | 点击视图选项卡、打开视图功能区、切到视图功能区、切换到视图选项卡、show the View ribbon、switch to the View tab |

## 通用口令

### 打开网站

| 标准口令 | 其他说法 |
| --- | --- |
| 打开 2048 | 打开2048网站、访问2048首页、带我去2048、打开二零四八网站、打开二零四八首页、go to 2048、visit 2048 |
| 打开 OpenReview | 打开OpenReview网站、访问OpenReview首页、带我去OpenReview、打开Open Review网站、打开Open Review首页、go to OpenReview、visit OpenReview |
| 打开 GitHub | 打开GitHub网站、访问GitHub首页、带我去GitHub、打开Git Hub网站、打开Git Hub首页、go to GitHub、visit GitHub |
| 打开 谷歌 | 打开Google网站、访问Google首页、带我去Google、打开谷歌网站、打开谷歌首页、go to Google、visit Google |
| 打开 必应 | 打开Bing网站、访问Bing首页、带我去Bing、打开必应网站、打开必应首页、go to Bing、visit Bing |
| 打开 百度 | 打开百度网站、访问百度首页、带我去百度、打开Baidu网站、打开Baidu首页、go to 百度、visit 百度 |
| 打开 arxiv.org | 打开arXiv网站、访问arXiv首页、带我去arXiv、打开arxiv首页、go to arXiv、visit arXiv |
| 打开 aclanthology.org | 打开ACL Anthology网站、访问ACL Anthology首页、带我去ACL Anthology、打开ACL 论文库网站、打开ACL 论文库首页、go to ACL Anthology、visit ACL Anthology |
| 打开 scholar.google.com | 打开Google Scholar网站、访问Google Scholar首页、带我去Google Scholar、打开谷歌学术网站、打开谷歌学术首页、go to Google Scholar、visit Google Scholar |
| 打开 www.zhihu.com | 打开知乎网站、访问知乎首页、带我去知乎、打开Zhihu网站、打开Zhihu首页、go to 知乎、visit 知乎 |
| 打开 www.bilibili.com | 打开哔哩哔哩网站、访问哔哩哔哩首页、带我去哔哩哔哩、打开B站网站、打开B站首页、go to 哔哩哔哩、visit 哔哩哔哩 |

### 切换到已有窗口或标签

| 标准口令 | 其他说法 |
| --- | --- |
| 切到 2048 | 切到二零四八、切回2048、帮我切到二零四八、回到已经打开的2048、切换到二零四八、switch to 2048、switch back to 2048 |
| 切到 OpenReview | 切到Open Review、切回OpenReview、帮我切到Open Review、回到已经打开的OpenReview、切换到Open Review、switch to OpenReview、switch back to OpenReview |
| 切到 GitHub | 切到Git Hub、切回GitHub、帮我切到Git Hub、回到已经打开的GitHub、切换到Git Hub、switch to GitHub、switch back to GitHub |
| 切到 Google | 切到谷歌、切回Google、帮我切到谷歌、回到已经打开的Google、切换到谷歌、switch to Google、switch back to Google |
| 切到 Bing | 切到必应、切回Bing、帮我切到必应、回到已经打开的Bing、切换到必应、switch to Bing、switch back to Bing |
| 切到 百度 | 切到Baidu、切回百度、帮我切到Baidu、回到已经打开的百度、切换到Baidu、switch to 百度、switch back to 百度 |
| 切到 arXiv | 切回arXiv、帮我切到arxiv、回到已经打开的arXiv、切换到arxiv、switch to arXiv、switch back to arXiv |
| 切到 ACL Anthology | 切到ACL 论文库、切回ACL Anthology、帮我切到ACL 论文库、回到已经打开的ACL Anthology、切换到ACL 论文库、switch to ACL Anthology、switch back to ACL Anthology |
| 切到 Google Scholar | 切到谷歌学术、切回Google Scholar、帮我切到谷歌学术、回到已经打开的Google Scholar、切换到谷歌学术、switch to Google Scholar、switch back to Google Scholar |
| 切到 知乎 | 切到Zhihu、切回知乎、帮我切到Zhihu、回到已经打开的知乎、切换到Zhihu、switch to 知乎、switch back to 知乎 |
| 切到 哔哩哔哩 | 切到B站、切回哔哩哔哩、帮我切到B站、回到已经打开的哔哩哔哩、切换到B站、switch to 哔哩哔哩、switch back to 哔哩哔哩 |
| 切到记事本窗口 | 切到记事本、回到记事本窗口、切回记事本、把记事本切到前台、switch to Notepad |
| 切到计算器窗口 | 切到计算器、回到计算器窗口、切回计算器、把计算器切到前台、switch to Calculator |
| 切到Word窗口 | 切到Word、回到Word窗口、切回Word、把Word切到前台、switch to Word |
| 切到VS Code窗口 | 切到VS Code、回到VS Code窗口、切回VS Code、把VS Code切到前台、switch to VS Code |
| 切到Excel窗口 | 切到Excel、回到Excel窗口、切回Excel、把Excel切到前台、switch to Excel |
| 切到Chrome窗口 | 切到Chrome、回到Chrome窗口、切回Chrome、把Chrome切到前台、switch to Chrome |

### 启动应用

| 标准口令 | 其他说法 |
| --- | --- |
| 打开浏览器 | 启动浏览器、帮我打开浏览器、调出浏览器、把浏览器打开、帮我启动browser、open browser、launch browser |
| 打开记事本 | 启动记事本、帮我打开记事本、调出记事本、把记事本打开、帮我启动Notepad、open Notepad、launch Notepad |
| 打开计算器 | 启动计算器、帮我打开计算器、调出计算器、把计算器打开、帮我启动Calculator、open Calculator、launch Calculator |
| 打开VS Code | 启动VS Code、帮我打开VS Code、调出VS Code、把VS Code打开、帮我启动Visual Studio Code、open Visual Studio Code、launch Visual Studio Code |
| 打开Word | 启动Word、帮我打开Word、调出Word、把Word打开、帮我启动Microsoft Word、open Microsoft Word、launch Microsoft Word |
| 打开Excel | 启动Excel、帮我打开Excel、调出Excel、把Excel打开、帮我启动Microsoft Excel、open Microsoft Excel、launch Microsoft Excel |
| 打开PowerPoint | 启动PowerPoint、帮我打开PowerPoint、调出PowerPoint、把PowerPoint打开、帮我启动PPT、open PPT、launch PPT |
| 打开Chrome | 启动Chrome、帮我打开Chrome、调出Chrome、把Chrome打开、帮我启动谷歌浏览器、open 谷歌浏览器、launch 谷歌浏览器 |
| 打开Edge | 启动Edge、帮我打开Edge、调出Edge、把Edge打开、帮我启动Microsoft Edge、open Microsoft Edge、launch Microsoft Edge |
| 打开Firefox | 启动Firefox、帮我打开Firefox、调出Firefox、把Firefox打开、帮我启动火狐浏览器、open 火狐浏览器、launch 火狐浏览器 |
| 打开微信 | 启动微信、帮我打开微信、调出微信、把微信打开、帮我启动WeChat、open WeChat、launch WeChat |
| 打开腾讯会议 | 启动腾讯会议、帮我打开腾讯会议、调出腾讯会议、把腾讯会议打开、帮我启动Tencent Meeting、open Tencent Meeting、launch Tencent Meeting |
| 打开飞书 | 启动飞书、帮我打开飞书、调出飞书、把飞书打开、帮我启动Feishu、open Feishu、launch Feishu |
| 打开钉钉 | 启动钉钉、帮我打开钉钉、调出钉钉、把钉钉打开、帮我启动DingTalk、open DingTalk、launch DingTalk |

### 窗口管理

| 标准口令 | 其他说法 |
| --- | --- |
| 最大化记事本 | 把记事本窗口最大化、帮我最大化记事本窗口、maximize the Notepad window |
| 最小化记事本 | 把记事本窗口最小化、帮我最小化记事本窗口、minimize the Notepad window |
| 还原记事本 | 把记事本窗口还原、帮我还原记事本窗口、restore the Notepad window |
| 关闭记事本 | 把记事本窗口关闭、帮我关闭记事本窗口、close the Notepad window |
| 最大化计算器 | 把计算器窗口最大化、帮我最大化计算器窗口、maximize the Calculator window |
| 最小化计算器 | 把计算器窗口最小化、帮我最小化计算器窗口、minimize the Calculator window |
| 还原计算器 | 把计算器窗口还原、帮我还原计算器窗口、restore the Calculator window |
| 关闭计算器 | 把计算器窗口关闭、帮我关闭计算器窗口、close the Calculator window |
| 最大化Word | 把Word窗口最大化、帮我最大化Word窗口、maximize the Word window |
| 最小化Word | 把Word窗口最小化、帮我最小化Word窗口、minimize the Word window |
| 还原Word | 把Word窗口还原、帮我还原Word窗口、restore the Word window |
| 关闭Word | 把Word窗口关闭、帮我关闭Word窗口、close the Word window |
| 最大化VS Code | 把VS Code窗口最大化、帮我最大化VS Code窗口、maximize the VS Code window |
| 最小化VS Code | 把VS Code窗口最小化、帮我最小化VS Code窗口、minimize the VS Code window |
| 还原VS Code | 把VS Code窗口还原、帮我还原VS Code窗口、restore the VS Code window |
| 关闭VS Code | 把VS Code窗口关闭、帮我关闭VS Code窗口、close the VS Code window |
| 最大化Excel | 把Excel窗口最大化、帮我最大化Excel窗口、maximize the Excel window |
| 最小化Excel | 把Excel窗口最小化、帮我最小化Excel窗口、minimize the Excel window |
| 还原Excel | 把Excel窗口还原、帮我还原Excel窗口、restore the Excel window |
| 关闭Excel | 把Excel窗口关闭、帮我关闭Excel窗口、close the Excel window |
| 最大化Chrome | 把Chrome窗口最大化、帮我最大化Chrome窗口、maximize the Chrome window |
| 最小化Chrome | 把Chrome窗口最小化、帮我最小化Chrome窗口、minimize the Chrome window |
| 还原Chrome | 把Chrome窗口还原、帮我还原Chrome窗口、restore the Chrome window |
| 关闭Chrome | 把Chrome窗口关闭、帮我关闭Chrome窗口、close the Chrome window |

### 按键和选区

| 标准口令 | 其他说法 |
| --- | --- |
| 全选 | 选中全部内容、全选当前内容、select all、select everything |
| 复制选中内容 | 复制选中的内容、把选中的内容复制到剪贴板、copy selection、copy selected text |
| 按 Tab 键 | 按一下 Tab、按一次制表键、press tab |
| 按 Shift+Tab | 按一下 Shift Tab、按住 Shift 按一下 Tab、press shift tab |
| 按空格键 | 按一下空格、按一次空格键、press space、press the space bar |

### 打开文档

| 标准口令 | 其他说法 |
| --- | --- |
| 打开最近的文档 | 打开刚才的文档、打开最新的 Word 文档、open my latest Word document |
| 打开选中的文档 | 打开我选中的文档、打开选中的 Word 文档、open the selected Word document |
