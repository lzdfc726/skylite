# Skylite

[简体中文](README.md) · **English**　|　[Architecture](#architecture) · [Setup and launch](#setup-and-launch) · [Local OCR](#local-ocr) · [API settings](#api-settings)

Skylite is an open-source voice assistant for Windows inspired by **Skydive**. It pairs a local harness with speech recognition and vision-language model APIs to recreate the experience of talking to your desktop. Point at a control, correct yourself mid-command, or hand off work while you keep using the screen. Skylite is an independent project with no official affiliation with Skydive.

Imagine reading a paper. You say “Find three papers on image segmentation and compare their results.” A moment later you say “Page down.” You want the page to turn while the comparison continues in the background. Three mechanisms make that possible.

- **Four parallel speech streams** give short commands a chance to finish early while longer streams listen for qualifiers and corrections.
- **Tiered delegation** handles familiar commands locally, asks Gemini Live to interpret context, and delegates complex analysis or independent subtasks to GPT when needed.
- **Action prefetching** prepares plans while you speak and locates controls while the screen is stable, reducing the work left after you finish.

## Three examples

### 1. Hearing “Next page … actually, previous page”

Skylite splits 16 kHz microphone audio into 20 ms frames. Fast streams A and B attempt early endpoints. Longer streams C and D listen for additional conditions. The four streams share the same audio and use two models. The arbiter checks how much each stream heard, whether direction and count agree, and whether the speaker changed their mind.

New speech revokes an early endpoint. For eligible short commands, a warm connection can replay the prefix and continue a fast stream that ended prematurely. The old connection loses its vote. Strong evidence can reduce the silence threshold to **200 ms** for paging and scrolling. Transcript arbitration and window checks still precede execution.

### 2. Choosing who handles a request

| Tier | Example | What happens |
| --- | --- | --- |
| 1 · Local rules | “Page down” | Once speech is resolved, Skylite maps the command directly to a keypress and checks focus. This saves a model planning call. |
| 2 · Gemini Live | Point at a control and say “Click here” | The model uses the screen near the time of speech, pointer context and available tools to interpret the target. An uncertain target may require clarification. |
| 3 · Explicit delegation | “Compare the results in three papers” | Gemini Live can handle the request, delegate to GPT, or split independent work into parallel jobs before synthesis. A paper count alone does not trigger delegation. |

Background jobs carry an ID and a revision. “Change task one to five papers” creates a new revision. Late results cannot overwrite it. “Stop” interrupts foreground work. “Cancel task one” and “Cancel all tasks” control the background queue. Only the foreground scheduler can send input to your desktop.

### 3. Preparing for “Click the toolbar”

While a native window stays still, Skylite can read visible labels locally and cache their locations. When you ask it to click a label, it checks Windows UI Automation first. If that yields no eligible control, local OCR can verify the text and location.

For eligible queries and drafts, matching interim transcripts can start a text-only plan. A change in the final wording, active window, permissions or task revision invalidates the candidate. Skylite waits at most 120 ms for a pending text preview. Prefetching cannot click, write files or submit jobs.

## Architecture

Solid arrows show recognition, decisions and execution. Dotted arrows show optional or cancellable preparation. Prefetching can overlap with planning. Each action still goes through permission and target checks.

```mermaid
flowchart TB
    subgraph Voice["01 · Speech recognition"]
        direction LR
        Mic["Microphone<br/>20 ms frames + VAD"] --> AB["A / B · Fast<br/>Early endpoints"]
        Mic --> CD["C / D · Long<br/>Later qualifiers"]
        AB --> Vote["Arbitration<br/>Coverage and conflicts"]
        CD --> Vote
    end
    subgraph Decide["02 · Decisions and delegation"]
        direction TB
        Local["L1 · Local rules and context"] -->|Plan needed| Live["L2 · Gemini Live"]
        Live -->|Delegate| GPT["L3 · GPT<br/>Single or parallel"]
        Local -->|Resolved| Check["Validate scope and plan"]
        Live --> Check
        GPT --> Check
    end
    subgraph Ahead["03 · Screen context and prefetching"]
        direction TB
        View["Active window and frame"] --> OCR["UI Automation<br/>Local OCR"]
        View -.-> Cloud["Cloud hints<br/>Optional"]
        OCR --> Cache["Targets and plans<br/>Window and revision"]
        Cloud --> Cache
        Draft["Text-only<br/>planning"] --> Cache
    end
    subgraph Front["05 · Foreground actions"]
        direction TB
        Verify["Check permissions, focus<br/>and target"] --> Input["Send Windows input"]
        Input --> Receipt["Check receipts and screen"]
    end
    subgraph Back["04 · Background tasks"]
        direction TB
        Job["Task ID and revision"] --> Read["Retrieve and analyze"]
        Read --> Deliver["Reports, citations and files"]
    end
    Voice -->|Selected transcript| Decide
    Voice -.->|Interim text| Ahead
    Decide --> Back
    Decide --> Front
    Ahead -.->|Candidates| Front
    style Voice fill:#eff6ff,stroke:#5082be,color:#153c70
    style Decide fill:#f4f0ff,stroke:#8b73c4,color:#432b76
    style Ahead fill:#fff6e2,stroke:#c08a28,color:#654107
    style Front fill:#e6f9f4,stroke:#279682,color:#104c41
    style Back fill:#eaf3ff,stroke:#5781b2,color:#163661
    classDef task fill:#ffffff,stroke:#8796ab,color:#15263d
    class Mic,AB,CD,Vote,Local,Live,GPT,Check,View,OCR,Cloud,Cache,Draft,Verify,Input,Receipt,Job,Read,Deliver task
```

## Setup and launch

Use Windows 11, Python 3.11 or later with Tk, and a microphone. Run these commands in PowerShell.

```powershell
git clone https://github.com/lzdfc726/skylite.git
Set-Location skylite
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[vision,test]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

1. Set `GEMINI_API_KEY` in your local `.env`. Gemini alone supports foreground voice control. For background jobs, also set `RELAY_BASE_URL` and `RELAY_API_KEY`. See the [configuration template](.env.example).
2. Run `& $py -m skylite doctor` to check audio devices and primary display capture. Double-click [Start-Voice-Studio.cmd](Start-Voice-Studio.cmd) or run `& $py -m skylite studio`.
3. Choose **Auto → Desktop preview**, turn off background tasks in the right panel, start listening and say “Page down.” Preview shows the proposed action. To send real input, switch to **Live · No clicks** or **Live · Allow clicks**. Press Esc to pause listening. Check the saved access mode when reopening the app.

For the command line, choose one of these examples.

```powershell
# Preview click targets with local OCR. Omitting --execute keeps desktop input off.
& $py -m skylite run --auto --allow-click --local-ocr --no-background-tasks

# Send real keyboard and scroll input with background tasks enabled. Left clicks stay off.
& $py -m skylite run --auto --execute --background-tasks
```

### Local OCR

The `[vision]` extra installs **RapidOCR and ONNX Runtime**. Text recognition runs locally and requires no OCR API key. For a minimal installation, use `& $py -m pip install -e .`.

- **Activation.** Voice Studio enables local OCR by default in **Desktop preview** and **Live · Allow clicks**. Set `OPENSKIDIVE_LOCAL_OCR=0` to disable it. On the command line, pass both `--allow-click` and `--local-ocr`.
- **Scope.** This path handles native, non-browser windows. Accessible controls take priority. OCR caches text boxes for the active window and rescans changed regions. For an explicit, low-risk label click, Skylite requires a unique match, two recognition passes with confidence of at least 0.93 each, and a location check. Ambiguous, uncertain or stale targets block the OCR click.
- **Cloud hints.** `Cloud prefetch` is off by default. Enabling it or passing `--precompute` can send screen content during idle periods to locate controls. Hints must agree with the current window and local evidence. Local OCR works independently. Speech recognition and online planning still use cloud services.

## API settings

These are model IDs used by the code. Check that your account or relay supports the relevant models and interfaces.

| Module | Recommended setup |
| --- | --- |
| Speech recognition | Use `GEMINI_API_KEY`. A/B/C use `gemini-transcribe-live-1` and D uses `gemini-3.5-transcribe-live`. The default opens four streams and warms spares. For lower concurrency, use `--asr-lanes 2` or `1`. Four-stream arbitration rules then no longer apply. |
| Vision and tool calls | Start in Auto with `GEMINI_MODEL=gemini-4-live`. The endpoint must support Live sessions and function calls. This variable controls the Live decision model only. |
| Local targets and prefetching | Windows UI Automation and local OCR need no API key. Start with local lookup. With cloud prefetch and local OCR enabled, Auto or Gemini can use `gemini-3.1-flash-lite` to locate targets in an available window crop. |
| GPT delegation and background jobs | Set `RELAY_BASE_URL=https://your-provider.example/v1` and `RELAY_API_KEY` using your HTTPS provider and key. Skylite appends `/responses` and requests `gpt-6.1-terra` with `reasoning.effort=none` and `summary=null`. Without a configured GPT backend, Auto retains Gemini foreground control and disables background jobs. |
| Fixed vision providers | Select **Qwen3-VL-Plus** to try Qwen separately. It uses `RELAY_*` and `/chat/completions`. To use a separate GPT endpoint, set both `MY_OWN_BASE_URL` and `MY_OWN_API_KEY`. This pair takes precedence for GPT. Fixed providers disable Auto background delegation. |
| Desktop and retrieval | Local keyboard and mouse actions require no additional API. When an isolated browser is needed, Skylite tries Edge, Chrome and Playwright Chromium in order. If necessary, run `& $py -m playwright install chromium`. |

**Data and permissions**　Online sessions send audio and may send transcripts, screen content or research material. Desktop preview limits input. Background access is a separate permission and may allow network requests and creation of requested files. Parallel streams and prefetching can incur additional charges. Close sensitive windows, keep credentials in your local `.env`, and keep logs and exports in `runs/` out of Git.

## Tests and latency

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

The offline suite uses simulated devices and models. A separate acoustic test played a fixed Mandarin page-down command through a speaker and captured it with a real microphone. Timing ran from the detected end of speech to receipt of one Page Down event by the foreground window, including cloud transcription. The idle group completed **11/12** attempts with a median of **1,303.6 ms** among successes. With background analysis running, **10/12** completed with a median of **1,296.1 ms**. Three attempts timed out during arbitration. The sample is too small to isolate the effect of background load. [Method and timeout analysis in Chinese](docs/unified-mic-latency.md)

[Speech arbitration](openskidive/voice_race.py) · [Delegation](openskidive/delegation.py) · [Local OCR](openskidive/grounding.py) · [Foreground scheduler](openskidive/scheduler.py) · [Background tasks](openskidive/agent_jobs.py) · [Design notes in Chinese](docs/integration-principles.md)

## License

[MIT](LICENSE) © 2026 lzdfc726
