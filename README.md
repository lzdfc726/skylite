# Skylite

**简体中文** · [English](README.en.md)　|　[整体架构](#整体架构) · [配置与运行](#配置与运行) · [本地 OCR](#本地-ocr) · [API 配置建议](#api-配置建议)

Skylite 是一个受 **Skydive** 启发的 Windows 开源语音桌面助手。它用本地执行框架（harness）连接语音识别与视觉语言模型（VL）的 API，尝试在 Windows 上复现 Skydive 的交互体验。你可以指着屏幕说出目标，在执行中改口，或把耗时工作交给后台。Skylite 是独立实现，与 Skydive 官方无隶属关系。

试想你正在读论文。你说“帮我找三篇图像分割论文，比较它们的实验结果”，随后继续看当前页面，说“向下翻一页”。Skylite 要听清后一句，及时翻页，还要让前面的研究继续进行。为此，它把工作分成三个部分。

- **四路并行转写**让短口令尽早得到结果，同时保留长通道听清后半句和改口。
- **分级委派**让本地规则处理明确指令，Gemini Live 理解需要上下文的请求，GPT 按需处理复杂分析或并行子任务。
- **动作预取**利用说话和界面稳定的时间准备计划、缓存控件位置，缩短说完之后的等待。

## 三个例子

### 1. 四路转写如何处理“下一页……不对，上一页”

麦克风按 16 kHz 采样，每 20 ms 送出一帧。A、B 快通道尝试提前收尾，C、D 长通道为后续条件保留更多语音。四路共用同一段录音，来自两个模型。仲裁器检查每个候选听到了哪一段、方向和次数是否一致，以及是否出现改口。

如果“下一页”之后还有声音，系统会撤销提前断句。符合条件时，已经收尾的快通道可用预热连接重放前缀，再接收余下语音。旧连接失去投票资格。对证据充分的翻页、滚动，连续静音门槛最低可降至 **200 ms**。实际执行还需通过终稿仲裁和窗口检查。

### 2. 谁来处理“翻页”“点这里”和“比较三篇论文”

| 层级 | 例子 | 处理方式 |
| --- | --- | --- |
| 一级 · 本地规则 | “向下翻一页” | 转写确定后直接映射成翻页动作，省去一次模型规划。发送前复核焦点。 |
| 二级 · Gemini Live | 指着屏幕说“点这里” | 结合语音时刻附近的画面、指向和可用工具理解目标。证据不足时停止或澄清。 |
| 三级 · 显式委派 | “比较三篇论文的实验结果” | Gemini Live 根据任务选择自行处理、交给 GPT，或将独立工作并行分派后汇总。指定篇数本身不会触发委派。 |

后台任务按编号和版本管理。说“把任务一改成五篇”会更新版本，迟到的旧结果无法覆盖新结果。说“停”只中断前台，说“取消任务一”或“取消全部任务”可以控制后台。只有前台调度器有权向当前桌面发送键鼠输入。

### 3. “点击工具栏”之前能先做什么

原生应用画面稳定时，Skylite 可以在本机识别可见文字并缓存位置。收到“点击工具栏”后，先检查 Windows UI Automation 的控件信息。若没有合适的控件，可用本地 OCR 核对文字和位置。

对于符合条件的查询或草稿，多路中间转写一致时还可提前生成候选计划。终稿、窗口、权限或任务版本发生变化时，候选作废。等待未完成的文本预取最多占用 120 ms。预取本身不能点击、写文件或提交后台任务。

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
- **识别范围**。用于非网页的原生窗口，优先使用可访问控件。OCR 缓存当前窗口的文字框，界面局部变化时只重扫相关区域。对于明确的低风险文字点击，要求标签唯一、两次识别置信度均至少为 0.93，并复核位置。重名、低置信度或目标变化会阻止该路径点击。
- **云端配合**。`Cloud prefetch` 默认关闭。打开它或使用 `--precompute` 后，程序可在空闲时发送画面以取得控件位置提示。提示必须与当前窗口及本地证据相符。本地 OCR 可以独立运行，语音识别和在线决策仍会使用云端。

## API 配置建议

下表列出本仓库使用的默认模型标识。请先确认账号或中继支持对应模型及接口。

| 模块 | 配置与建议 |
| --- | --- |
| 语音识别 | 使用 `GEMINI_API_KEY`。A/B/C 使用 `gemini-transcribe-live-1`，D 使用 `gemini-3.5-transcribe-live`。默认四路并预热备用连接。并发额度紧张时可在 CLI 加 `--asr-lanes 2` 或 `1`，会失去四路专用的仲裁策略。 |
| 视觉决策与工具调用 | `GEMINI_MODEL=gemini-4-live`。建议先用 Auto，确认端点支持 Live 会话和函数调用。修改此变量仅改变 Live 决策模型。 |
| 桌面定位与预取 | Windows UI Automation 和本地 OCR 无需密钥。先尝试本地定位。启用云端预取后，Auto 或 Gemini 在本地 OCR 开启且有窗口区域时会用 `gemini-3.1-flash-lite` 识别候选目标。 |
| GPT 委派与后台任务 | 配置 `RELAY_BASE_URL=https://your-provider.example/v1` 和 `RELAY_API_KEY`，替换为实际 HTTPS 地址和密钥。程序追加 `/responses`，默认请求 `gpt-6.1-terra`，`reasoning.effort=none`、`summary=null`。没有可用的 GPT 配置时，Auto 保留 Gemini 前台功能，后台任务不可用。 |
| 固定视觉模型 | 要单独测试 Qwen，可在界面选 **Qwen3-VL-Plus**。它使用 `RELAY_*` 和 `/chat/completions`。如同时使用独立 GPT 服务，成对配置 `MY_OWN_BASE_URL` 和 `MY_OWN_API_KEY`，GPT 优先使用这组配置。固定模型模式不启用 Auto 的后台委派。 |
| 前台与检索 | 本地键鼠执行无需额外 API。需要独立浏览器时，程序依次尝试 Edge、Chrome、Playwright Chromium。缺少浏览器时可执行 `& $py -m playwright install chromium`。 |

**数据与权限**　在线模式会发送音频，按任务还可能发送转写、画面或研究材料。预览模式仅限制桌面输入，后台权限单独控制。开启后台后可联网，并在明确要求和授权下新建文件。多路连接和预取可能产生额外费用。请关闭敏感窗口，将密钥留在本机 `.env`，不要提交 `runs/` 中的日志和导出文件。

## 测试与延迟

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

离线回归使用模拟设备和模型。另一次实机测试使用扬声器播放固定口令“向下翻一页”，真实麦克风采集，云端转写，计时到前台窗口收到一次 Page Down。后台空闲时成功 **11/12**，成功样本中位数 **1,303.6 ms**。后台分析时成功 **10/12**，中位数 **1,296.1 ms**。总计 3 次仲裁超时。样本量较小，尚不足以判断后台负载的影响。[测量方法与超时分析](docs/unified-mic-latency.md)

[语音仲裁](openskidive/voice_race.py) · [委派逻辑](openskidive/delegation.py) · [本地 OCR](openskidive/grounding.py) · [前台调度](openskidive/scheduler.py) · [后台任务](openskidive/agent_jobs.py) · [设计取舍](docs/integration-principles.md)

## 许可证

[MIT](LICENSE) © 2026 lzdfc726
