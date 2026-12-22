# Skylite

**简体中文** · [English](README.en.md)　|　[技术详解](#三项技术如何协作) · [整体架构](#整体架构) · [性能实测](#性能实测) · [配置与运行](#配置与运行) · [本地 OCR](#本地-ocr) · [API 配置建议](#api-配置建议)

Skylite 是一个受 **Skydive** 启发的 Windows 开源语音桌面助手。它用本地执行框架（harness）连接语音识别与视觉语言模型（VL）的 API，尝试在 Windows 上复现 Skydive 的交互体验。你可以指着屏幕说出目标，在执行中改口，或把耗时工作交给后台。Skylite 是独立实现，与 Skydive 官方无隶属关系。

试想你正在读论文。你说“帮我找三篇图像分割论文，比较它们的实验结果”，随后继续看当前页面，说“向下翻一页”。Skylite 要听清后一句，及时翻页，还要让前面的研究继续进行。为此，它把工作分成三个部分。

- **四路并行转写**让短口令尽早得到结果，同时保留长通道听清后半句和改口。
- **分级委派**让本地规则处理明确指令，Gemini Live 理解需要上下文的请求，GPT 按需处理复杂分析或并行子任务。
- **动作预取**利用说话和界面稳定的时间准备计划、缓存控件位置，缩短说完之后的等待。

## 三项技术如何协作

### 1. 四路转写让识别和断句同时进行

说“向下翻一页”时，Skylite 以 16 kHz 采集单声道音频，每 20 ms 就把一帧送往已预热的识别连接。快通道可以在本地仍在判断你是否说完时请求终稿。等本地断句后，仲裁器有机会直接利用已经到达的结果，省下等待云端收尾的时间。

| 通道 | 语音起点前保留的音频 | 收尾策略 | 作用 |
| --- | ---: | --- | --- |
| A | 100 ms | 强音停止约 120 ms 后尝试收尾 | 尽早返回短口令 |
| B | 200 ms | 约 220 ms 后尝试收尾 | 多听一小段，核对方向和次数 |
| C | 320 ms | 短句约 350 ms，较长语句保留至本地断句 | 保留句尾的数量和追加条件 |
| D | 500 ms | 跟随本地断句 | 用另一款模型核对完整语音 |

这些时间是[通道调度参数](openskidive/voice_race.py)。普通桌面指令开头约 800 ms 内，A、B 通常至少等约 340 ms 静音，以免把词中停顿当作句尾。发言超过这一阶段后，C 通常和 D 一起听到本地断句。四路使用两款模型，[仲裁器](openskidive/asr_decision.py)会降低同源结果的重复权重，核对语音覆盖度、动作、方向、次数和否定词，最终选取一条原始转写。

- **提前断句**。单步翻页或滚动在两路完整终稿一致，或跨模型稳定证据包含长通道时，可将普通桌面的默认静音门槛从 600 ms 降到 200 ms。临时转写需稳定至少 160 ms 且覆盖最新强音。符合条件的文字点击、启动或切换应用分别可用 240 ms、320 ms 门槛。
- **处理改口**。听到“下一页……不对，上一页”时，续说会撤销提前断句。已截断的 A、B 各可通过备用连接重放前缀并续收一次，旧连接的迟到结果失效。
- **决定能否执行**。断句后仍要核对终稿。以翻页为例，C、D 的完整终稿一致，快通道只停在两者共同的严格前缀，且没有否定或追加条件时，可以提前通过。参数冲突、改口和写入操作保留更严格的检查。符合条件的短口令在断句后最多等 3 秒，普通请求最多等 8 秒，两者都受全局超时限制。超时不会放宽执行条件。[断句与仲裁规则](docs/short-command-timing.md)

一次实际翻页中，B 的终稿在声学句尾后约 **697 ms** 到达，本地在 **709.8 ms** 确认断句，随后仅用 **3.8 ms** 完成转写选择。窗口在 **747.7 ms** 收到按键。这是 24 次尝试中唯一一次低于 800 ms 的结果。[完整分布见下方](#性能实测)。

### 2. 分级委派让复杂任务和桌面操作共存

同样提到“论文”，用户可能希望打开当前网页，也可能希望得到一份比较报告。[统一入口](openskidive/intake.py)先确定要交付的结果、允许的操作和已有上下文，再决定还需要哪一级模型参与。

| 层级 | 例子 | 处理与交接 |
| --- | --- | --- |
| 一级 · 本地规则 | “向下翻一页” | 转写确定后直接映射到 Page Down，核对前台焦点后发键，省去一次模型规划。 |
| 二级 · Gemini Live | 指着页面说“点这里” | 结合语音时间附近的画面、指向和可用工具提出动作。执行器复核窗口及目标。信息不足时暂停或澄清。 |
| 三级 · 显式委派 | “找三篇论文，比较实验结果并标出来源” | 保留篇数、来源与交付要求。Gemini Live 可以自行处理、交给 GPT，或分派可独立完成的子任务。篇数本身不会触发委派。 |

以论文比较为例，后台先取得可用材料。若选择 `parallel_tasks`，[任务管理器](openskidive/agent_jobs.py)在可用并发额度内一次最多处理 3 项，每项单独读取和分析，收齐证据后再汇总。后台分析模型只接收任务材料和必要的任务标识，无法操作前台键鼠。此时再说“翻页”，前台仍能单独响应。

说“把任务一改成五篇”会递增任务版本，保留仍适用的资料，阻止旧版本覆盖新结果。说“停”只中断前台，说“取消任务一”或“取消全部任务”控制后台。若要求“整理成 Word 然后打开”，后台负责创建文件，前台核对版本和焦点后再打开。

### 3. 动作预取把文字定位和计划生成提前

以“点击工具栏”为例，Skylite 在原生窗口稳定后就可以建立文字索引。空闲时，调度器会在画面稳定至少 140 ms 后尝试预扫描，两次预扫描调度至少间隔 550 ms。收到指令时先查 Windows UI Automation 的控件信息。若没有匹配控件，且指令是明确、低风险的文字点击，再使用[本地 OCR](openskidive/grounding.py)。

| 画面状态 | OCR 做什么 | 省下的工作 |
| --- | --- | --- |
| 新窗口、区域或版本变化 | 扫描窗口区域，记录文字、位置与置信度 | 可在用户下达指令前完成首次识别 |
| 局部变化 | 比较前后两帧，扩大变化区域以覆盖完整文字，重扫该区域 | 保留未变化区域的文字框 |
| 画面未变 | 复用已有索引，仅对目标附近的小图再识别一次 | 省去整窗文字检测和识别 |

缓存命中后仍要复核标签唯一性、置信度和位置。可选的云端定位可以补充图标坐标。若画面已变化或坐标与本地文字不符，系统丢弃该提示。[安装与启用方法](#本地-ocr)

**文本预取也在并行进行。** 至少两路中间转写指向同一意图时，符合条件的查询或草稿可以提前规划。终稿到达后，[调度器](openskidive/scheduler.py)核对原话、窗口、权限、任务版本和执行代次。未完成的预取最多再等 120 ms，过期或超时就走常规路径。后台研究请求跳过这类通用预取。预取本身不能点击、写文件或提交任务。

## 整体架构

实线表示识别、决策与执行，虚线表示可选或可取消的预取。预取和决策可以并行，实际动作要经过权限与目标复核。

```mermaid
flowchart TB
    subgraph Voice["01 · 语音识别"]
        direction LR
        Mic["麦克风<br/>20 ms 分帧与 VAD"] --> AB["A / B 快通道<br/>提前收尾"]
        Mic --> CD["C / D 长通道<br/>听完追加条件"]
        AB --> Vote["语义仲裁<br/>覆盖度、改口、冲突"]
        CD --> Vote
    end
    subgraph Decide["02 · 分级决策与委派"]
        direction TB
        Local["一级 · 本地规则与会话"] -->|需要规划| Live["二级 · Gemini Live"]
        Live -->|委派| GPT["三级 · GPT<br/>单项或并行"]
        Local -->|已确定| Check["校验操作范围与计划"]
        Live --> Check
        GPT --> Check
    end
    subgraph Ahead["03 · 桌面感知与动作预取"]
        direction TB
        View["前台窗口与画面"] --> OCR["UI Automation<br/>本地 OCR"]
        View -.-> Cloud["云端定位<br/>可选"]
        OCR --> Cache["候选目标与计划<br/>按窗口与版本缓存"]
        Cloud --> Cache
        Draft["文本<br/>预规划"] --> Cache
    end
    subgraph Front["05 · 前台执行"]
        direction TB
        Verify["权限、焦点、目标复核"] --> Input["Windows 键鼠输入"]
        Input --> Receipt["输入回执与画面验证"]
    end
    subgraph Back["04 · 后台任务"]
        direction TB
        Job["任务编号与版本"] --> Read["独立检索与分析"]
        Read --> Deliver["汇总、引用与文件交付"]
    end
    Voice -->|选定原话| Decide
    Voice -.->|中间转写| Ahead
    Decide --> Back
    Decide --> Front
    Ahead -.->|候选动作| Front
    style Voice fill:#eff6ff,stroke:#5082be,color:#153c70
    style Decide fill:#f4f0ff,stroke:#8b73c4,color:#432b76
    style Ahead fill:#fff6e2,stroke:#c08a28,color:#654107
    style Front fill:#e6f9f4,stroke:#279682,color:#104c41
    style Back fill:#eaf3ff,stroke:#5781b2,color:#163661
    classDef task fill:#ffffff,stroke:#8796ab,color:#15263d
    class Mic,AB,CD,Vote,Local,Live,GPT,Check,View,OCR,Cloud,Cache,Draft,Verify,Input,Receipt,Job,Read,Deliver task
```

## 配置与运行

需要 Windows 11、带 Tk 的 Python 3.11 或更高版本，以及麦克风。在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/lzdfc726/skylite.git
Set-Location skylite
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[vision,test]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

1. 在本机 `.env` 中填写 `GEMINI_API_KEY`。先体验前台语音控制只需 Gemini。需要后台任务时，再填写 `RELAY_BASE_URL` 和 `RELAY_API_KEY`。参见[配置模板](.env.example)。
2. 运行 `& $py -m skylite doctor` 检查音频设备与主屏捕获。双击 [Start-Voice-Studio.cmd](Start-Voice-Studio.cmd)，或运行 `& $py -m skylite studio`。
3. 选择 **Auto → Desktop preview**，先关闭右栏后台任务，开始监听后说“向下翻一页”。预览会显示候选动作。需要实际控制时，选择 **Live · No clicks** 或 **Live · Allow clicks**。按 Esc 暂停监听。再次启动时请检查上次保存的权限。

也可以直接用命令行启动。以下两条命令任选其一。

```powershell
# 预览目标，开启本地 OCR，关闭后台任务。省略 --execute 就不会注入输入。
& $py -m skylite run --auto --allow-click --local-ocr --no-background-tasks

# 允许真实键盘和滚动操作，开启后台任务，保持左键点击关闭。
& $py -m skylite run --auto --execute --background-tasks
```

### 本地 OCR

安装命令中的 `[vision]` 包含 **RapidOCR 和 ONNX Runtime**。文字识别在本机执行，无需 OCR API 密钥。只需基本功能时，可安装 `& $py -m pip install -e .`。

- **启用方式**。Voice Studio 在 **Desktop preview** 和 **Live · Allow clicks** 中默认启用本地 OCR。设 `OPENSKIDIVE_LOCAL_OCR=0` 可关闭。命令行需要同时传入 `--allow-click --local-ocr`。
- **识别范围**。用于非网页的原生窗口，优先使用可访问控件。对于明确的低风险文字点击，要求标签唯一、两次识别置信度均至少为 0.93，并复核位置。重名、低置信度或目标变化会阻止该路径点击。
- **云端配合**。`Cloud prefetch` 默认关闭。打开它或使用 `--precompute` 后，程序可在空闲时发送画面以取得控件位置提示。提示必须与当前窗口及本地证据相符。本地 OCR 可以独立运行，语音识别和在线决策仍会使用云端。

## API 配置建议

先用 [`.env.example`](.env.example) 配好 Gemini，验证语音和前台操作，再根据任务开通 GPT 或云端画面预取。下表区分本地接口、发送到模型的数据，以及模型返回后由谁处理。

| 模块与接口 | 输入和输出 | 默认配置与建议 |
| --- | --- | --- |
| [流式转写](openskidive/voice_race.py) · `live.connect`、`send_realtime_input`、`receive` | 各通道接收 PCM 音频和起止标记，返回临时转写和终稿。`Policy.decide` 在本地仲裁。 | `GEMINI_API_KEY`。A/B/C 用 `gemini-transcribe-live-1`，D 用 `gemini-3.5-transcribe-live`。默认 4 路，另有最多 4 路备用连接。并发受限时可用 `--asr-lanes 2` 或 `1`，四路专用规则随之关闭。 |
| [意图与规划](openskidive/intake.py) · `choose`、`scope`、`plan_goal` | 本地先确定归属和允许范围。目标仍不明确时，Gemini Live 将转写和必要上下文转成结构化计划，交给 [`bind_plan`](openskidive/objectives.py) 校验。 | `GEMINI_MODEL=gemini-4-live`。需要支持 Live 会话和函数调用。此变量控制决策模型，转写模型单独配置。 |
| [桌面定位](openskidive/providers.py) · `propose`、`prepare`、`generate_content` | `propose` 按需根据指令和画面提出下一步。`prepare` 预取可见目标。Auto 或 Gemini 同时启用本地 OCR 和云端预取且有窗口区域时，`generate_content` 接收窗口裁图，返回标签、控件中心与文字锚点。 | 先用本地 UI Automation 和 RapidOCR。按需开启 `--precompute`，上述裁图路径使用 `gemini-3.1-flash-lite`。 |
| [后台分派](openskidive/delegation.py) · Gemini Live 函数调用 | `live_task` 由 Gemini 处理，`delegate_task` 交给 GPT，`parallel_tasks` 并发处理独立项。系统按当前任务版本和允许操作校验工具选择。 | Auto 模式需同时启用后台权限并配好 GPT。缺少 GPT 配置时仍可用 Gemini 前台控制。 |
| [GPT 执行](openskidive/agent_tools.py) · `POST /responses` | 后台把任务材料和请求编号发给 GPT，读取结构化分析或汇总。前台视觉委派还可能附带画面。 | `RELAY_BASE_URL` 填写含版本路径的 HTTPS 根地址，如 `https://your-provider.example/v1`，另填 `RELAY_API_KEY`。程序追加 `/responses`，请求 `gpt-6.1-terra`，`reasoning.effort=none`、`summary=null`。 |
| [Windows 执行](openskidive/windows.py) · `SendInput` | 只有通过校验的前台步骤才能注入键鼠输入。系统分别记录输入回执和可观察到的画面变化。 | 不需要模型密钥。`--execute` 允许实际输入，左键点击还需 `--allow-click`。 |

**其他配置**　固定选择 Qwen3-VL-Plus 时，`RELAY_*` 用于 `POST /chat/completions`。若 GPT 使用另一家服务，成对填写 `MY_OWN_BASE_URL` 和 `MY_OWN_API_KEY`，GPT 优先使用这组配置。固定模型模式不启用 Auto 后台委派。独立浏览器依次尝试 Edge、Chrome 和 Playwright Chromium，必要时运行 `& $py -m playwright install chromium`。

**数据与权限**　在线模式会发送音频，按任务还可能发送转写、画面或研究材料。预览模式仅限制桌面输入，后台权限单独控制。开启后台后可联网，并在明确要求和授权下新建文件。多路连接和预取可能产生额外费用。请关闭敏感窗口，将密钥留在本机 `.env`，不要提交 `runs/` 中的日志和导出文件。

## 性能实测

### 语音结束到窗口收到按键

在同一台 Windows 机器上用扬声器播放固定的中文合成口令“向下翻一页”，真实麦克风采集，四路 Gemini 云端转写。起点是从麦克风波形匹配出的口令末尾，终点是测试窗口收到一次 Page Down。计时包含断句、转写仲裁和实际按键投递，截止于窗口回调，未计入画面重绘。

| 版本和负载 | 成功 | 1 秒内 | 2 秒内 | 成功 P50 | 成功 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 优化前 · 后台空闲 | 11/12 | 1/12 | 9/12 | 1,334.6 ms | 2,668.2 ms |
| 当前版 · 后台空闲 | 11/12 | 2/12 | 11/12 | 1,303.6 ms | 1,489.4 ms |
| 优化前 · 后台分析 | 11/12 | 0/12 | 8/12 | 1,401.5 ms | 3,269.5 ms |
| 当前版 · 后台分析 | 10/12 | 3/12 | 10/12 | 1,296.1 ms | 1,563.8 ms |
| **当前版 · 合计** | **21/24** | **5/24** | **21/24** | **1,303.6 ms** | **1,514.9 ms** |

**2 秒内完成率从 70.8% 提高到 87.5%，总成功率从 91.7% 降至 87.5%。** 优化前有 2 次被测试口令白名单拦截，当前版有 3 次转写仲裁超时，两版均未出现重复按键。两组都使用四路转写，对比的是一组断句、重接和仲裁改动，无法单独量出增加通道的收益。各工况仅 12 次，后台负载的影响还需更多样本验证。

| 当前版本的耗时分解 | 样本 | P50 | P95 |
| --- | ---: | ---: | ---: |
| 声学句尾 → 本地确认断句 | 24 | 804.5 ms | 822.6 ms |
| 确认断句 → 选定转写 | 21 | 535.0 ms | 662.4 ms |
| 选定转写 → 窗口收到按键 | 21 | 33.3 ms | 52.6 ms |

**为什么 200 ms 门槛仍会等更久？** 10 次触发短门槛的口令中，VAD 最后一个有声帧比声学句尾晚约 204 ms，断句时已累计的静音中位数为 530 ms。只有等转写证据满足条件，系统才会降低门槛。该组断句中位数为 735.4 ms，10 次均成功。其余 14 次沿用 600 ms，成功 11 次。两组的证据质量不同，不能直接用差值推算收益。[测量方法与超时分析](docs/unified-mic-latency.md)

### 后台复杂任务

当前版本的负载组运行了 **4 个五项分析任务，全部完成**。任务涵盖端侧、云端和混合推理、流式语音识别、实时屏幕理解。每个任务由 Gemini Live 选择 `parallel_tasks`，GPT 分项分析后汇总。12 次带负载的前台口令结束时，均有 1–3 个 GPT 请求在途。

| 计时范围 | 样本数 | 中位耗时 |
| --- | ---: | ---: |
| Gemini Live 选择并确认分派工具 | 4 | 2.51 s |
| GPT 单项分析 | 20 | 5.93 s |
| GPT 汇总 | 4 | 7.48 s |
| 后台任务提交至完成 | 4 | **24.64 s** |

任务总耗时为 21.22–26.10 s。子任务并行执行，各阶段中位数不能相加。这里统计的是五项分析任务，论文下载和 Word 交付没有计入。

### 本地 OCR 定位

在 Intel Core Ultra 7 255H 上，使用 RapidOCR 3.10.1 和 ONNX Runtime 1.24.4，对一幅含 8 个中文标签的 1280 × 720 合成窗口做对照。模型预热后轮换三种缓存状态，每种 30 次。计时覆盖 `Index.lookup` 提交、识别、目标小图复读和校验。全部 90 次都定位到“工具栏”。

| 缓存状态 | 测试条件 | P50 | P95 |
| --- | --- | ---: | ---: |
| 整窗扫描 | 没有可用索引 | 658.4 ms | 800.6 ms |
| 局部更新 | 仅右下角状态文字变化 | 64.5 ms | 77.2 ms |
| 缓存命中 | 画面未变，复用索引并复读目标 | **35.3 ms** | **44.1 ms** |

这张测试图上，缓存命中比整窗扫描少用约 **623 ms**。测试使用内存中的图像，不含屏幕捕获、语音、联网或鼠标输入。用下方脚本独立复跑 90 次，三种状态的 P50 依次为 670.0、67.8、36.3 ms。页面密度、字体和设备都会影响实际表现。

<details>
<summary>复测本地 OCR 定位</summary>

在项目根目录，用已安装 `[vision]` 的虚拟环境运行下方 Python 代码。需要 Windows 微软雅黑字体。每行依次输出扫描模式、样本数、P50 和 P95，单位为毫秒。脚本只在测试中重置索引以控制起始状态。

```python
import asyncio
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont
from openskidive.grounding import Index

font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts/msyh.ttc"), 36)
region = (0, 0, 1280, 720)

def frame(badge):
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    labels = ["工具栏", "文件", "编辑", "视图", "帮助", "搜索", "主页", badge]
    for i, label in enumerate(labels):
        xy = (70 + (i % 4) * 300, 70 + (i // 4) * 480)
        draw.text(xy, label, font=font, fill="#111111")
    return SimpleNamespace(window=123, pixels=image)

async def bench():
    index = Index()
    current = frame("状态二")
    seeds = {"full": None}
    try:
        for mode, ref in [("partial", frame("状态一")), ("cached", current)]:
            index.last = None
            await index.lookup(ref, region, 1, "工具栏", "演示", None)
            seeds[mode] = index.last
        modes = list(seeds)
        times = {key: [] for key in modes}
        for i in range(-1, 30):
            offset = i % 3
            for key in modes[offset:] + modes[:offset]:
                index.last = seeds[key]
                start = perf_counter_ns()
                hit, mode = await index.lookup(current, region, 1, "工具栏", "演示", None)
                ms = (perf_counter_ns() - start) / 1e6
                assert mode == key and hit.label == "工具栏" and hit.source == "ocr"
                assert 65 <= hit.point[0] <= 185 and 70 <= hit.point[1] <= 125
                if i >= 0:
                    times[key].append(ms)
        for key, values in times.items():
            p95 = sorted(values)[math.ceil(len(values) * 0.95) - 1]
            print(key, len(values), round(median(values), 1), round(p95, 1))
    finally:
        index.close()

asyncio.run(bench())
```

</details>

除特别说明外，P50 取样本中位数，P95 取排序后第 ⌈0.95 × 样本数⌉ 项。语音延迟只统计成功动作，断句阶段包含全部尝试。单个工况的成功样本只有 10 或 11 条，P95 等于该组最大值。各阶段分位数独立计算。

## 离线回归测试

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

离线回归使用模拟设备和模型。排查实机延迟时，可将 `asr_endpoint`、`asr_decision` 和动作回执按同一轮语音对照，另用 `ocr_scan`、`visual_lookup`、`agent_tool` 和 `agent_state` 查看定位与后台进度。

[语音仲裁](openskidive/voice_race.py) · [委派逻辑](openskidive/delegation.py) · [本地 OCR](openskidive/grounding.py) · [前台调度](openskidive/scheduler.py) · [后台任务](openskidive/agent_jobs.py) · [设计取舍](docs/integration-principles.md)

## 许可证

[MIT](LICENSE) © 2026 lzdfc726
