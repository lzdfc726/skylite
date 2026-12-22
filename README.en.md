# Skylite

[简体中文](README.md) · **English**　|　[Design](#how-the-three-mechanisms-work-together) · [Architecture](#architecture) · [Setup and launch](#setup-and-launch) · [Local OCR](#local-ocr) · [API settings](#api-settings)

Skylite is an open-source voice assistant for Windows inspired by **Skydive**. It pairs a local harness with speech recognition and vision-language model APIs to recreate the experience of talking to your desktop. Point at a control, correct yourself mid-command, or hand off work while you keep using the screen. Skylite is an independent project with no official affiliation with Skydive.

Imagine reading a paper. You say “Find three papers on image segmentation and compare their results.” A moment later you say “Page down.” You want the page to turn while the comparison continues in the background. Three mechanisms make that possible.

- **Four parallel speech streams** give short commands a chance to finish early while longer streams listen for qualifiers and corrections.
- **Tiered delegation** handles familiar commands locally, asks Gemini Live to interpret context, and delegates complex analysis or independent subtasks to GPT when needed.
- **Action prefetching** prepares plans while you speak and locates controls while the screen is stable, reducing the work left after you finish.

## How the three mechanisms work together

### 1. Transcription overlaps with end-of-speech detection

For “Page down,” Skylite captures mono audio at 16 kHz and sends a frame to warm recognition connections every 20 ms. Fast streams can request final transcripts while the local detector is still checking for more speech. By the time the detector closes the utterance, the arbiter may already have the evidence it needs.

| Stream | Audio retained before speech onset | When it tries to finish | Purpose |
| --- | ---: | --- | --- |
| A | 100 ms | About 120 ms after the last strong frame | Return a short command early |
| B | 200 ms | About 220 ms after the last strong frame | Listen a little longer for direction and count |
| C | 320 ms | About 350 ms for short phrases, or the local endpoint for longer ones | Catch a trailing quantity or qualifier |
| D | 500 ms | At the local endpoint | Check the full utterance with a different model |

These are [stream scheduling parameters](openskidive/voice_race.py). During roughly the first 800 ms of a normal desktop command, A and B typically wait for at least 340 ms of silence to avoid splitting a word. For longer speech, C usually stays open with D until the local endpoint. The four streams use two models. The [arbiter](openskidive/asr_decision.py) discounts correlated votes, checks audio coverage, action, direction, count and negation, and selects one original transcript.

- **Earlier endpoints.** For a single page turn or scroll, two matching full transcripts or stable cross-model evidence that includes a long stream can lower the usual desktop silence threshold from 600 ms to 200 ms. Interim evidence must remain stable for at least 160 ms and cover the latest strong frame. Eligible label clicks can use 240 ms and app launches or switches can use 320 ms.
- **Corrections.** In “Next page … actually, previous page,” resumed speech revokes the early endpoint. A and B can each replay the prefix on a spare connection and resume once. Late results from the replaced connection are discarded.
- **Permission to act.** The final transcript still goes through arbitration. For example, matching full navigation transcripts from C and D can resolve a stalled fast stream that contains only a strict prefix of both, provided there is no negation or further clause. Conflicting arguments, corrections and writes receive stricter checks. After the endpoint, eligible short commands can wait up to 3 seconds for final evidence, and ordinary requests up to 8 seconds. The global timeout caps both. A timeout never relaxes execution checks. [Endpoint and arbitration rules in Chinese](docs/short-command-timing.md)

### 2. Tiered delegation keeps the desktop available during longer jobs

Two requests about papers can have very different goals. One might ask to open the current page, the other to deliver a comparison. The [intake layer](openskidive/intake.py) binds the requested outcome, allowed operations and existing context before deciding which model capabilities are needed.

| Tier | Example | Processing and handoff |
| --- | --- | --- |
| 1 · Local rules | “Page down” | Map the accepted transcript to Page Down, verify focus and send the key. This saves a model planning call. |
| 2 · Gemini Live | Point at a page and say “Click here” | Use screen and pointer context near the time of speech to propose an action. The executor checks the current window and target. Missing evidence can trigger a pause or clarification. |
| 3 · Explicit delegation | “Find three papers, compare their results and cite the sources” | Preserve the count, source constraints and delivery requirements. Gemini Live can handle the task, delegate to GPT or assign independent subtasks. The number of papers alone does not trigger delegation. |

For a comparison, the background job first retrieves suitable material. If Live selects `parallel_tasks`, the [job manager](openskidive/agent_jobs.py) processes up to three items at once within the available capacity. Each worker reads and analyzes its item. Synthesis follows once the required evidence is available. Analysis models receive task material and necessary identifiers without access to the foreground keyboard or mouse, so another “Page down” can proceed independently.

“Change task one to five papers” advances the revision and retains usable sources. Older results cannot overwrite the revision. “Stop” interrupts foreground work. “Cancel task one” and “Cancel all tasks” control the queue. For “Create a Word report and open it,” the background job creates the file and the foreground checks its revision and the active window before opening it.

### 3. Prefetching moves target lookup and planning earlier

For “Click the toolbar,” Skylite can index text once the native window settles. While idle, the scheduler can start a scan after at least 140 ms of screen stability. It spaces background scan requests at least 550 ms apart. When the request arrives, it checks Windows UI Automation first. If no suitable control is available, an explicit, low-risk label click can use [local OCR](openskidive/grounding.py).

| Screen state | OCR work | Work saved |
| --- | --- | --- |
| New window, region or revision | Scan the window region and index labels, boxes and confidence scores | The initial scan can finish before the command arrives |
| Local change | Compare frames, expand the changed region to include complete labels and rescan it | Retain boxes outside that region |
| Unchanged frame | Reuse the index and reread a small crop around the target | Skip full-window detection and recognition |

Even on a cache hit, Skylite checks that the label is unique, both readings meet the confidence threshold and the two locations agree. Optional cloud hints can help locate an adjacent icon. Skylite drops hints when the relevant pixels change or the coordinates disagree with local text. [Local OCR setup](#local-ocr)

**Text planning can overlap with speech too.** When at least two interim transcripts agree on the intent, eligible queries or drafts can start a preview. At finalization the [scheduler](openskidive/scheduler.py) checks the wording, window, permissions, task revision and execution generation. It waits at most 120 ms more for a pending preview, then takes the normal path if the result is stale or late. Background research skips generic text previews. Prefetching cannot click, write files or submit jobs.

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
- **Scope.** This path handles native, non-browser windows. Accessible controls take priority. For an explicit, low-risk label click, Skylite requires a unique match, two recognition passes with confidence of at least 0.93 each, and a location check. Ambiguous, uncertain or stale targets block the OCR click.
- **Cloud hints.** `Cloud prefetch` is off by default. Enabling it or passing `--precompute` can send screen content during idle periods to locate controls. Hints must agree with the current window and local evidence. Local OCR works independently. Speech recognition and online planning still use cloud services.

## API settings

Start with Gemini in the [`.env.example` template](.env.example). Check voice and foreground control before adding GPT or cloud target prefetching. The table shows which data crosses each interface and where the result goes.

| Module and interface | Input and output | Defaults and recommendations |
| --- | --- | --- |
| [Streaming ASR](openskidive/voice_race.py) · `live.connect`, `send_realtime_input`, `receive` | Each stream receives PCM audio and activity markers and returns interim and final transcripts. `Policy.decide` arbitrates locally. | Set `GEMINI_API_KEY`. A/B/C use `gemini-transcribe-live-1` and D uses `gemini-3.5-transcribe-live`. Four active streams can have up to four warm spares. For lower concurrency use `--asr-lanes 2` or `1`. Four-stream rules then switch off. |
| [Intake and planning](openskidive/intake.py) · `choose`, `scope`, `plan_goal` | Local rules bind ownership and scope. For unresolved goals, Gemini Live turns the transcript and necessary context into a structured plan. [`bind_plan`](openskidive/objectives.py) validates it. | Set `GEMINI_MODEL=gemini-4-live`. The endpoint must support Live sessions and function calls. The transcription models are configured separately. |
| [Screen targets](openskidive/providers.py) · `propose`, `prepare`, `generate_content` | `propose` suggests the next step from the command and screen when needed. `prepare` prefetches targets. With local OCR and cloud prefetch active in Auto or Gemini, `generate_content` can take a window crop and return labels, control centers and text anchors. | Start with local UI Automation and RapidOCR. Opt in with `--precompute`. The cropped-window path uses `gemini-3.1-flash-lite`. |
| [Background routing](openskidive/delegation.py) · Gemini Live function calls | `live_task` keeps work on Gemini, `delegate_task` assigns it to GPT, and `parallel_tasks` processes independent items concurrently. The dispatcher checks allowed operations and the current task revision. | Use Auto, enable background jobs and configure GPT. Without GPT credentials, Gemini foreground control remains available. |
| [GPT workers](openskidive/agent_tools.py) · `POST /responses` | Background workers send task material and a request ID, then read a structured analysis or synthesis. Delegated foreground vision requests may also include a screen image. | Set `RELAY_BASE_URL` to your HTTPS API root including the version, such as `https://your-provider.example/v1`. Set `RELAY_API_KEY`. Skylite appends `/responses` and requests `gpt-6.1-terra` with `reasoning.effort=none` and `summary=null`. |
| [Windows execution](openskidive/windows.py) · `SendInput` | Only a validated foreground action can inject input. Input receipts and observed screen changes are recorded separately. | No model key is needed for input. Enable real control with `--execute` and add `--allow-click` for left clicks. |

**Other options**　Fixed Qwen3-VL-Plus mode uses `RELAY_*` with `POST /chat/completions`. For a separate GPT provider, set both `MY_OWN_BASE_URL` and `MY_OWN_API_KEY`. GPT gives this pair priority. Fixed models disable Auto background delegation. Isolated browsing tries Edge, Chrome and Playwright Chromium in order. If needed, run `& $py -m playwright install chromium`.

**Data and permissions**　Online sessions send audio and may send transcripts, screen content or research material. Desktop preview limits input. Background access is a separate permission and may allow network requests and creation of requested files. Parallel streams and prefetching can incur additional charges. Close sensitive windows, keep credentials in your local `.env`, and keep logs and exports in `runs/` out of Git.

## Offline regression tests

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

Offline tests use simulated devices and models. For a live run, correlate `asr_endpoint` and `asr_decision` with the action receipt for the same utterance. Inspect `ocr_scan` and `visual_lookup` for target lookup, and `agent_tool` and `agent_state` for background progress.

[Speech arbitration](openskidive/voice_race.py) · [Delegation](openskidive/delegation.py) · [Local OCR](openskidive/grounding.py) · [Foreground scheduler](openskidive/scheduler.py) · [Background tasks](openskidive/agent_jobs.py) · [Design notes in Chinese](docs/integration-principles.md)

## License

[MIT](LICENSE) © 2026 lzdfc726
