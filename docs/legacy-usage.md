# 兼容模式与历史操作指南

以下说明保留原版入口和实验条件。单独的 `run --scheduler` 仅用于兼容原有调度器。使用整合版请从[项目首页](../README.md)开始，参阅[整合版语音实测](unified-mic-latency.md)。本页的命令均从仓库根目录执行。

## 本机启动

在项目根目录打开 PowerShell。下面的旧版命令假设已经创建本目录的 `.venv`。新环境使用 Windows 11 x64、带 Tk 的 Python 3.11 以上版本，运行以下命令。实测环境为 Python 3.14.3。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

所有命令均可在不激活虚拟环境的情况下运行。本机 Windows 应用控制策略拦截了 pip 生成的 openskidive.exe 启动器，以下统一使用已验证的 Python 模块入口。先检查工具声明、录音设备与主屏捕获。此命令在本机读取一帧并编码，随后释放，不联网。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m openskidive doctor
& $py -m pytest -q
```

## 测延迟

### 不用 API 密钥

```powershell
& $py -m openskidive bench --count 5
& $py -m openskidive bench --count 5 --silence-ms 300
& $py -m openskidive interrupt --count 20
```

- `bench` 利用 Windows 中文语音合成生成“向下滚动一格”，按原速送入 VAD。断句后用固定工具调用替代 Gemini。程序将 WM_MOUSEWHEEL 发给自己的测试窗口，收到消息后窗口变色，抓屏核对像素。无语义识别、网络或推理时间。只运行一个测试窗口，保持其可见并且不要移动。
- `interrupt` 在 20 步滚动序列中播放“停一下”的 PCM 数据给检测器。只记录动作调度时间，不向其他窗口发输入，不通过扬声器播放。取消后再观察 250 毫秒。
- 若系统没有中文桌面语音，可为任一命令加 `--wav 路径`。WAV 须为单声道、16 kHz、16 位有符号 PCM，含一条清晰指令。合成样本缓存于 `runs/`。

### 接入 Gemini Live

在本机 `.env` 中添加 `GEMINI_API_KEY`，保留已有配置。也可直接使用进程环境变量 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`。不要提交或分享密钥。新环境可用以下命令创建该文件。

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

默认使用 `gemini-4-live`。账号需具备对应 Live 模型的使用权限。在线模式会产生服务端调用费用。[Google Live API](https://aistudio.google.com/docs/live-api/capabilities)

```powershell
& $py -m openskidive bench --live --count 5
& $py -m openskidive bench --live --mic --count 5
```

第一条命令将与离线组相同的语音发往 Gemini。第二条使用麦克风，等提示后逐次说“向下滚动一格”，每次等窗口变色再说。可用 `--device 1` 指定 doctor 所列的输入设备。在线测试只发语音和专用窗口内通过纯色检查的小块画面。屏幕遮挡会影响验收。只接受向下一格的滚动，其他调用记录为失败。

### 可选的 GPT 对照测试

`bench --relay` 从环境变量或 `.env` 读取 `RELAY_BASE_URL`（HTTPS API 根路径，含版本号）和 `RELAY_API_KEY`。程序向其下的 `/responses` 请求 [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) 原生 Computer Use，使用 `reasoning.effort="none"`、`reasoning.summary=null` 和 `store=false`。不会修改现有环境文件或其他模型设置。

```powershell
& $py -m openskidive bench --relay --count 1
& $py -m openskidive bench --live --relay --count 2
```

第一条以固定指令替代语音理解，只有 Terra 联网。第二条实测 Gemini 语音识别、Terra 动作生成、Windows 消息投递和界面确认。Relay 只接收固定的滚动任务和通过纯色校验的 250 × 85 窗口截块，每轮最多两次付费请求，默认超时 30 秒。只允许向测试窗口发送经核验的向下一格滚动。遇到其他动作、待确认检查或目标遮挡时停止这一轮。此选项不改变 `run` 的执行路径。

### 从任意页面打开或切换应用

在 `run` 中说“打开腾讯会议”或“切换到微信”。Gemini 调用 `open_application`，本地按应用名查索引，无需在截图中定位图标或搜索开始菜单。常规 `run` 仍会传输主屏和语音。仅在加上 `--execute` 时才真正操作。

下面的预览命令不联网、不录音、不截屏，不会启动应用。第一条列出本机已识别的应用，第二条检查单个口令，第三条复用同一份索引处理多条完整转写。

```powershell
& $py -m openskidive apps
& $py -m openskidive apps "打开腾讯会议"
@("打开腾讯会议", "切换到微信") | & $py -m openskidive apps --stdin
```

实际启动可用 `& $py -m openskidive apps "打开腾讯会议" --execute`。外部转写可接入 `--stdin`，按 UTF-8 每行一条口令顺序处理。只传入用户已确认的最终文本，避免将中间假设、网页文本或重复转写当成指令。此入口独立于 Gemini，不做语音识别或实时插话检测。

程序启动时索引本机开始菜单中的打包应用与可直接启动的程序，并用 [PROFILES](../openskidive/apps.py) 补充常用别名、App Paths 及部分安装路径。重启后可识别安装变化。说“打开记事本”或“启动计算器”可直接匹配唯一应用。Voice Studio 可通过模型把用途描述关联到本机候选。程序不执行快捷方式附加参数，遇到重名或无法确认的目标会停止。

| 当前状态 | 行为 |
| --- | --- |
| 已在前台 | 返回 `app_already_active`，不重复启动 |
| 最小化或位于后台 | 校验窗口所属进程路径，恢复或请求前台。系统拒绝切换时返回 `app_focus_denied` |
| 没有可见窗口 | 调用已索引的启动程序。等待期间不重复启动同一应用。仅驻留托盘的应用如何响应由客户端决定 |
| 未收录或存在歧义 | 返回 `app_not_indexed` 或 `app_ambiguous`，不猜测目标 |

`app_ready` 表示检测到目标进程的可见前台窗口，且窗口未最小化或挂起。登录完成、会议可加入等应用内部状态还需另行确认。启动后最多等 8 秒，等待期间 `run` 仍可响应插话。已发给系统的启动请求无法撤回。日志分开记录动作方式 `app_route`、句尾到命令发出 `end_to_dispatch_ms`、命令到前台窗口 `dispatch_to_window_ms` 及句尾到前台窗口 `end_to_window_ms`，不记录应用名和安装路径。

### 实时决策调度器（可选）

以下命令使用项目虚拟环境的 Python。第一条在本机回放“停一下”，不会访问网络、读取桌面或投递系统输入。第二条开始使用麦克风和云端服务，默认只打印预览。第三条额外启用后台桌面分析。

```powershell
& .\.venv\Scripts\python.exe -m openskidive interrupt --scheduler --count 20
& .\.venv\Scripts\python.exe -m openskidive run --scheduler
& .\.venv\Scripts\python.exe -m openskidive run --scheduler --precompute
```

**数据流和费用**　调度模式把语音发给 Gemini Transcribe Live（默认 `gemini-3.5-transcribe-live`，可用 `--transcribe-model` 替换）。默认按顺序复用转写连接。默认 Auto 模式允许 Gemini 和配置的 GPT 中转按需接收主屏截图、当前转写指令、指向提示和最近 6 条意图结果。请求解释论文时会把标题和摘要发给负责内容生成的模型。只允许 Gemini 处理时，选择 **Gemini Live** 或使用 `--decision gemini`。开启 `--precompute` 后，即使没有说话，也会在主屏画面变化并稳定后上传截图并产生服务调用。请在无敏感内容的桌面上测试。

**Voice Studio**　[浏览器、论文和 Word 的验收步骤](voice-acceptance.md)包含英文和中文口令。更新环境可运行 `& .\.venv\Scripts\python.exe -m pip install -e ".[test]"`。从项目目录运行 `& .\.venv\Scripts\python.exe -m openskidive.launcher`，打开面板时麦克风关闭。

**浏览器后退和前进**　在前台浏览器里说“后退”“帮我返回上一页”或“前进”，也可以说 “Go back” 或 “Go forward”。两种 Live control 模式都支持。单说“上一页”“下一页”仍为页面上下翻动，“上一个标签页”切换标签。

第一条指令还没发出按键时，紧接着说“后退一个页面”等同向指令只执行一次。说“停一下”取消，说“前进”则改为前进。等后退完成后再说“后退”，会再退一页。程序在本机比较操作前后的网页地址，地址未变化或无法读取时会提示，并停止执行后续分句。

**切到已打开的页面或窗口**　在 Voice Studio 里说“帮我切到 Open Review”“切到设计笔记窗口”或“切到 Project A 的标签页”。程序按标题查找，也能从其他应用切回浏览器。Preview 只显示目标，两种 Live control 模式都能切换。唯一匹配在本机处理。需要模型消歧时，会发送匹配的标题、动作类型和指令上下文。详见[调度规则](scheduler.md)。

| 决策参数 | 传输方式 |
|---|---|
| `--decision auto`（默认） | 本地优先，Gemini Live 处理常规视觉操作。复杂任务、论文内容和符合条件的失败重试使用 GPT-6.1 Terra。详见[模型路由](scheduler.md#自动选择决策模型) |
| `--decision gemini` | 使用 `GEMINI_MODEL` 或 `gemini-4-live`。前台和预计算使用隔离的 Live 会话 |
| `--decision qwen` | 向 `RELAY_BASE_URL` 下的 `/chat/completions` 发送图文，使用 `qwen3-vl-plus` |
| `--decision gpt` | 向同一中转的 `/responses` 发送图文，使用 `gpt-6.1-terra`，推理档位 none，关闭摘要和存储 |

转写始终需要 Gemini 密钥。选中中转还需要 `RELAY_API_KEY`，请确认允许该服务接收桌面截图。通用目标通过 Gemini 函数调用或中转流式单行动作提交，执行权在本地调度器。原有 `bench --relay` 的原生 Computer Use 基准保持独立。

**快捷指令和通用目标**　Voice Studio 默认使用调度器。也可在命令行加 `--scheduler`。重开面板后，先用 Preview 查看首步。Live 模式会实际操作桌面，任务需要点链接时选择允许左键的模式。说“停一下”中断当前任务，按 Esc 停止会话。

| 可以这样说 | 程序如何处理 |
|---|---|
| 打开浏览器、打开 2048、访问 example.org | 分别试这三条短指令。转写后本地解析，打开 2048 指向 `https://play2048.co/` |
| 打开浏览器，然后打开 2048，然后玩 2048 | 逐步确认前台应用和网页地址，看到棋盘后才进行局面决策 |
| 用浏览器帮我找 Night Heron 的观鸟资料 | 模型按当前画面选一步。搜索词来自口述，搜索位置由明确指令、前台页面和会话上下文确定 |
| 执行任务，找到这个项目的版本记录，然后进入最新版本 | 将整句保留为目标，逐步观察并选择导航操作 |
| 输入 Hello World | 仅填写已聚焦的空白 HTTPS 网页输入框，不自动回车 |

通用目标最多 15 次决策、90 秒。可启动的应用仍限本地索引，模型推断的点击会核验可访问控件。自绘界面、跨域重定向或无法核验的变化可能让任务停止。[任务循环和验证边界](scheduler.md)说明了如何看待模型给出的完成状态。

- 先试“下一页”“向下滚动三格”“移动到这里”。“移动到 CVPR”会尝试匹配已准备好的唯一标签。单独说标签不会触发缓存。否定、改口和部分敏感指令会被拒绝，规则无法覆盖所有自然语言。
- Voice Studio 遇到本地未识别的完整语句时，会把原话和当前截图交给所选模型做意图判断，可能增加调用费用。闲聊应被忽略。对于“我想看看某个公开网站”这样的请求，若模型认定了具体的公开网站，程序会先检查口述网址和已有别名。找不到直接入口时，Live 模式会按当前搜索策略查找口述名称，再尝试定位官网链接。不要在私密场景中开启。
- “点击 openreview.net”会按可见标签查找控件。匹配失败后模型用原话和新画面重新定位，重名时只能在已有候选中选择。已经发出但未核实的点击最多再做一次只读检查，禁止自动重试。
- `--execute` 允许真实桌面操作。左键点击还需 `--allow-click`。可选 `--early-move` 仅允许临时转写命中指向或缓存后提前移动鼠标，命中即占用本轮，后续修订不会再次执行。不要在敏感页面开启。
- 明确以“然后”“接着”等连接的普通命令最多拆成 5 步。只有收到窗口就绪或落点等可验证反馈，并取得新画面，才继续下一步。支持浏览器位移验证、2048 画面复查和论文页面地址核对。普通点击后无法确认结果时会停在 `unverified_step`。预览只展示第一步。
- 日志 `decision` 记录意图、来源、场景版本和结果，`decision_ms` 从开始选择来源计到动作入队，`decision_to_result_ms` 计到回执。它们不含语音识别耗时。故障和过期结果不会自动重试原操作。诊断与边界见[调度说明](scheduler.md)。

### 原有桌面助手（不加 `--scheduler`）

**即使是预览模式，run 也会向 Gemini 发送麦克风语音和主显示器画面。** 请先关闭私密窗口，优先在测试桌面操作。启动后移动到目标窗口再说话。默认只显示工具调用，模型的语音回复以转写文字显示。首版不播放语音，避免扬声器回声误触发。

```powershell
& $py -m openskidive run
& $py -m openskidive run --execute
& $py -m openskidive run --execute --allow-click
```

- 先试“往下滚动三格”“上一页”“移动到搜索框”。滚轮要求鼠标处于前台窗口。默认不向模型提供点击工具，最后一条命令才允许实际左击。点击没有支付、发送等业务级识别和确认能力，切勿在敏感页面开启。
- 说“向下滚动二十格”，滚动时开口说“停一下”。本地检测连续两帧语音就撤销旧动作，不用等模型理解“停”。插话会取消旧序列，已经发出的事件不能撤回。每个新发言仅允许一个工具，滚动每格间隔 80 毫秒。
- 按 Esc 或 Ctrl+C 退出。Esc 是全局按键状态检测，不拦截按键，前台程序也可能收到。网络断开或捕获异常时退出，手动重新启动新会话。
- `--silence-ms 500` 控制断句等待，20 毫秒的整数倍，范围 200–1500。短指令可试 300，复合指令建议从 500 开始。`--vad 2` 调节 WebRTC VAD 严格度（0–3）。`--fps 15` 控制本地采集率，云端最多每秒一帧。`--timeout 10` 控制等待工具的秒数。
- 实际桌面操作包括打开或切换已收录应用、滚轮、翻页、Home、End、移动鼠标与可选左击。页面内操作校验前台窗口，移动或点击前还会比较画面目标附近的像素。这些措施不能保证模型一定看对目标。没有任意键盘输入、脚本、OpenAI、Codex 或本地语音关键词通道。

### 用鼠标指给助手看

`run` 默认开启 `--pointing`。先在主屏前台窗口试用预览模式，窗口里只放测试内容。

```powershell
& $py -m openskidive run --pointing
& $py -m openskidive run --no-pointing
```

1. 在目标上停留约 0.2 秒，说“把鼠标移到这里”。或者围着目标画一个闭合的小圈，说“移动到刚才圈的地方”。画圈无需按键。
2. 要划线或框选，可以按住 Ctrl 移动鼠标，然后松开。横向或纵向划线指向线段中点，沿对角线划过矩形指向矩形中心。普通左键拖选也会被识别。应用仍会收到原始鼠标和按键事件。
3. 看到 `[preview] move_to_mark mark=circle` 等提示后，可加 `--execute` 测试实际移动。只有同时指定 `--execute --allow-click` 才能实际点击。任何手势本身都不会触发操作。当前工具不支持复制、粘贴或编辑正文。

本地在内存中滚动保留最近 3 秒的鼠标样本、全屏缩略图与鼠标附近的原始像素。每轮最多选一个指向，优先使用近期明确手势，否则取开口附近的停留点。按语音活动区间对齐，没有逐词时间戳。请在同一前台窗口完成动作，发言中有多个目标时分开说。

开启后会向 Gemini 发送本轮指向类型、相对时间、位置和范围。有视频发送额度时，预览图还会带绿色指向标记，圈选和划线等手势会附橙框局部图。标记只添加到模型输入，不会画到本地桌面。距上一张图不足一秒时先发位置提示，不为截图延迟断句。使用 `--no-pointing` 可关闭轨迹采样、历史缓冲和指向工具，原有语音和主屏预览仍会发送。

运行 `& $py -m pytest -q tests/test_pointing.py tests/test_sdk.py` 可以离线回放合成手势，测试无需联网或操作桌面。

## 查看结果

每次运行打印 JSONL 路径。日志不含音频、图像、工具参数或 API 密钥。使用单一运行记录复算 P50 和 P95，避免将在线、离线结果混在一起。

```powershell
$file = Get-ChildItem .\runs -Filter *.jsonl | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($file) { & $py -m openskidive report $file.FullName }
```

`preview` 为预览，`dispatched` 为 Windows 已接受输入，`verified` 在窗口测试中代表确认变色。`no_tool_timeout` 表示时限内没有匹配的工具调用，`stale_turn` 表示模型返回的轮次过期。统计只计算实际发出或已验证的样本。

桌面记录中的 `mark_kind` 表示指向类型，`mark_zoom` 表示有无附加局部图。`mark_to_frame_ms` 是历史画面与指向参考时刻的有符号时间差。`stale_mark`、`scene_changed`、`target_changed` 分别表示指向失效、页面大幅变化或局部变化。此时请重新指向并说出要求。轨迹和坐标不写入 JSONL。

## 代码导览

| 文件 | 职责 |
| --- | --- |
| [audio.py](../openskidive/audio.py) | 20 毫秒音频块、前导缓冲、手动语音端点与原速回放 |
| [pointing.py](../openskidive/pointing.py) | 短期画面与轨迹、手势识别、语音时间对齐、局部标注和页面复核 |
| [apps.py](../openskidive/apps.py) 和 [winapps.py](../openskidive/winapps.py) | 本地应用索引、口令匹配、窗口识别与启动确认 |
| [gemini.py](../openskidive/gemini.py) | Live 长连接、非阻塞工具、身份匹配、回执和服务端取消 |
| [relay.py](../openskidive/relay.py) | 仅测试窗口使用的 GPT-6.1 Terra Responses API 对照路径 |
| [control.py](../openskidive/control.py) | 发言版本、白名单、超时、重复调用拦截、逐步执行和中断 |
| [windows.py](../openskidive/windows.py) | 独立采集线程、坐标映射、前台校验和 SendInput |
| [bench.py](../openskidive/bench.py) | 专用窗口、离线对照组和插话测试 |
| [metrics.py](../openskidive/metrics.py) | 单调时间戳、JSONL、最近秩百分位 |
| [__main__.py](../openskidive/__main__.py) | 命令行、任务生命周期和桌面执行适配器 |
