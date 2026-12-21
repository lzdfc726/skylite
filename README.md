# OpenSkiDive Unified

**用语音操控 Windows，同时让后台处理耗时任务。** 你可以一边让助手查论文、做比较，一边继续翻页或切换应用。说“停”可以打断当前桌面动作，已经提交的研究任务会继续运行。

[快速开始](#快速开始) · [整体架构](#整体架构) · [延迟实测](#延迟实测) · [设计取舍](docs/integration-principles.md) · [历史模式与操作指南](docs/legacy-usage.md)

| 你说 | 系统如何处理 |
| --- | --- |
| “向下翻一页” | 多路转写核对方向与次数，前台检查当前窗口并发送一次 Page Down。 |
| “在谷歌学术搜索图像分割” | 在前台浏览器操作指定页面。 |
| “找三篇图像分割论文并比较” | 后台独立检索和分析，前台继续接收口令。 |
| “把任务一改成五篇” | 更新任务版本，保留可复用的材料，丢弃旧版本迟到的结果。 |
| “整理成 Word，然后打开” | 根据权限新建文件。若焦点已切换，保留文件供稍后打开。 |

## 整体架构

整合版将 Phase 1+2 的语音和前台优化接入 Phase 3 的会话与任务管理。语音、桌面观察和后台任务可以并行推进，只有前台调度器能向用户桌面发送输入。

```mermaid
flowchart TD
    Mic["麦克风 · 20 ms 分帧<br/>噪声门与语音活动检测"] --> Fast["A / B 快通道<br/>尝试提前收尾"]
    Mic --> Long["C / D 长通道<br/>保留后半句与改口"]
    Fast --> Vote["转写仲裁<br/>覆盖度、语义一致性、风险"]
    Long --> Vote
    Vote -->|选定原话| Intake["统一入口<br/>识别意图与操作范围"]
    Vote -.->|中间转写| Prefetch["动作预取<br/>计划、草稿、屏幕目标"]
    Screen["桌面帧、窗口、指向与 OCR"] -.-> Prefetch
    Intake -->|需要规划| Plan["Gemini Live<br/>按需规划与显式委派"]
    Prefetch -.->|复用| Plan
    Intake -->|明确指令| Bind["绑定处理方与执行范围"]
    Plan --> Bind
    Bind --> Jobs["后台任务管理<br/>任务编号、版本和取消"]
    Bind --> Front["前台调度器<br/>核对权限、焦点和目标"]
    Screen -->|最新画面| Front
    Prefetch -.->|目标仍有效| Front
    Front --> Win["Windows 本地执行器<br/>键鼠输入与画面验证"]
    Jobs --> Work["独立检索与分析<br/>Gemini / GPT 任务"]
    Win --> Session["会话状态<br/>操作回执与带版本的结果"]
    Work --> Session
    classDef speech fill:#eaf2ff,stroke:#5486c4,color:#153c70
    classDef decision fill:#f2edff,stroke:#896bcd,color:#402878
    classDef foreground fill:#dff7f2,stroke:#279682,color:#104c41
    classDef background fill:#fff3dc,stroke:#c08a28,color:#654107
    class Mic,Fast,Long,Vote speech
    class Intake,Plan,Bind,Prefetch decision
    class Screen,Front,Win foreground
    class Jobs,Work background
```

实线表示处理路径，虚线表示可以取消的预取。未通过仲裁的口令可以等待补充证据、要求澄清或停止。预取结果需要复核，不能自行触发输入。

## 关键机制

### 多通道加速

麦克风按 16 kHz 采样，四路语音识别共享同一条音频时间线，使用不同长度的前导音频和收尾策略。A、B 尽早返回候选，C、D 为长句、追加条件和改口保留证据。A、B、C 默认使用 `gemini-transcribe-live-1`，D 使用 `gemini-3.5-transcribe-live`。因此四条连接只覆盖两个模型，仲裁会区分证据来源。

快通道若在句中停顿时提前结束，短口令可以通过预热连接重放前缀并续收。每条快通道最多替换一次，旧连接的迟到结果失效。仲裁从候选里选取一条完整原话，避免拼接出用户没说过的命令。

### 分级决策

| 层级 | 负责的判断 | 例子 |
| --- | --- | --- |
| 语音与风险 | 是否可以提前断句，证据是否足够执行 | 单步翻页或滚动可降至 200 ms 静音，部分文字点击可降至 240 ms，已知应用启动或切换可降至 320 ms。续说会撤销提前断句。 |
| 本地能力与任务归属 | 确定的快捷指令直接绑定处理方，保留数量、目标和来源约束 | 翻页交给前台，取消指定任务交给会话管理。 |
| 语义规划与委派 | 只为尚未确定的部分调用模型 | Gemini Live 根据允许的工具选择 `live_task`、`delegate_task` 或 `parallel_tasks`，分别对应自行处理、交由 GPT 处理或并行委派。 |
| 执行与回执 | 检查权限、任务版本、窗口和页面，记录实际结果 | 写入和改口保留严格校验。已经发送的步骤先核对回执，避免重复执行。 |

### 动作预取

- **说话时预规划**。符合条件的中间转写可提前准备查询计划或草稿。终稿到达后，核对原话、语音编号、窗口、执行代次、权限和任务版本。候选未返回时最多再等 120 ms，超时就走常规路径。
- **画面稳定时预定位**。可用本地 OCR 提前识别目标。打开 `Cloud prefetch` 后，还会利用空闲时的画面变化预计算候选目标。实际点击前重新检查窗口和目标区域。
- **失效就丢弃**。改口、切窗、任务改版或权限变化都可能让预取失效。预取不能点击、写文件或提交后台任务。涉及后台研究的请求会跳过通用语音预规划。

### 前后台隔离与打断

前台操作和后台任务使用独立的执行状态。后台按任务编号和版本保存进度，新语音可以抢占旧的前台操作。说“停”只中断前台，说“取消任务一”只取消指定任务，说“取消全部任务”才取消全部后台任务。按 Esc 可以暂停监听。

## 快速开始

在 Windows 11 上使用带 Tk 的 Python 3.11 或更高版本。以下命令使用 PowerShell。

```powershell
git clone https://github.com/lzdfc726/openskidive-unified.git
Set-Location openskidive-unified
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[test]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

参照[环境变量模板](.env.example)填写本机 `.env`。请勿提交密钥。

| 配置 | 用途 |
| --- | --- |
| `GEMINI_API_KEY` | 在线语音识别与 Gemini Live 决策。账号需要具备对应模型的访问权限。 |
| `GEMINI_MODEL` | Live 决策模型，默认 `gemini-4-live`。四路转写使用单独的模型配置。 |
| `RELAY_BASE_URL`、`RELAY_API_KEY` | GPT 委派与相关后台能力。填写 HTTPS API 根地址，包含版本路径，程序会追加 `/responses`。 |
| `OPENSKIDIVE_SEARCH_ENGINE` | 默认搜索引擎，示例使用 `bing`。 |

运行 `& $py -m openskidive doctor` 检查设备和主屏捕获。双击 [Start-Voice-Studio.cmd](Start-Voice-Studio.cmd)，选择 **Auto**，确认标题末尾是 **Unified**。首次建议使用 **Desktop preview**，关闭右栏后台任务，试说“向下翻一页”。预览成功后再按需启用 **Live · No clicks** 或 **Live · Allow clicks**。后续启动请核对上次保存的权限。

也可以直接从命令行启动预览，关闭后台任务。

```powershell
& $py -m openskidive run --unified --no-background-tasks
```

- **桌面权限**。命令行省略 `--execute` 时不会注入键鼠输入。实际控制需加 `--execute`，左键点击还需 `--allow-click`。`--local-ocr` 与 `--precompute` 分别控制本地 OCR 和云端画面预取。
- **后台权限**。桌面预览仍可联网。Auto 下后台任务独立控制，获准后可检索资料并按要求创建文件。独立浏览器依次尝试 Edge、Chrome 和 Playwright Chromium。需要安装后者时运行 `& $py -m playwright install chromium`。
- **数据与费用**。在线模式会发送音频，按功能还可能发送转写、画面或任务材料。云端画面预取默认关闭，开启后空闲时也可能上传画面。请先关闭敏感窗口，并留意多路连接和模型调用费用。运行记录与导出文件保存在 `runs/`，不会随源码提交。

## 延迟实测

用扬声器播放固定口令“向下翻一页”，真实麦克风采集，四路云端转写。计时从麦克风中匹配到的口令末尾开始，到前台测试窗口实际收到一次 Page Down 为止。每种工况各 12 次，P50 只统计成功动作。

| 当前整合版 | 成功 | 1 秒内完成 | 成功动作 P50 |
| --- | ---: | ---: | ---: |
| 后台空闲 | 11/12 | 2/12 | 1,303.6 ms |
| 后台运行复杂任务 | 10/12 | 3/12 | 1,296.1 ms |

**200 ms 是有条件的静音门槛。** 24 次尝试中有 10 次触发，全组只有 1 次在 800 ms 内收到按键。3 次仲裁超时均出现在沿用 600 ms 门槛的组中。小样本无法确定后台负载的影响，测试也未覆盖画面重绘或自然对话。详见[实测分解与超时分析](docs/unified-mic-latency.md)。

## 测试与代码导览

以下命令使用模拟设备和模型，无需 API 密钥。第二条从模拟断句开始计时，仅测调度和仲裁开销。

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
& $py -B -X utf8 tests/replay_unified_latency.py --version unified --trials 30
```

| 模块 | 源码 | 设计与验证 |
| --- | --- | --- |
| 采集与仲裁 | [音频](openskidive/audio.py) · [语音状态](openskidive/speech.py) · [通道调度](openskidive/voice_race.py) · [仲裁](openskidive/asr_decision.py) | [断句规则](docs/short-command-timing.md) · [断句测试](tests/test_adaptive_endpoint.py) |
| 目标与委派 | [统一入口](openskidive/intake.py) · [模型路由](openskidive/model_router.py) · [委派](openskidive/delegation.py) | [整合原则](docs/integration-principles.md) |
| 前台与预取 | [调度器](openskidive/scheduler.py) · [目标定位](openskidive/grounding.py) · [Windows 执行](openskidive/windows.py) | [桌面操作](docs/desktop-controls.md) · [指令库](docs/command-library.md) |
| 后台与会话 | [任务管理](openskidive/agent_jobs.py) · [隔离浏览器](openskidive/agent_browser.py) · [会话](openskidive/phase3_session.py) | [后台机制](docs/phase3.md) · [整合回归](tests/test_unified.py) · [离线验收](docs/unified-acceptance.md) |
