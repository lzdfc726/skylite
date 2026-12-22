# Skylite

[简体中文](README.md) · **English**　|　[Design](#how-the-three-mechanisms-work-together) · [Architecture](#architecture) · [Performance](#performance) · [Setup and launch](#setup-and-launch) · [Local OCR](#local-ocr) · [API settings](#api-settings)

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

In one measured page turn, B returned a final transcript about **697 ms** after the acoustic end of speech. The local endpoint arrived at **709.8 ms**, leaving **3.8 ms** for transcript selection. The window received the key at **747.7 ms**. This was the only one of 24 attempts under 800 ms. [See the full results](#performance).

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

## Performance

### From the end of speech to a key event

A speaker played the same synthesized Mandarin page-down command on one Windows machine. A real microphone captured it and four Gemini streams transcribed it in the cloud. Timing starts at the end of the phrase matched in the microphone waveform and stops when the test window receives a single Page Down event. It includes endpoint detection, arbitration and key delivery. Screen repaint time is excluded.

| Version and load | Successful | Within 1 s | Within 2 s | Success P50 | Success P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline · Idle | 11/12 | 1/12 | 9/12 | 1,334.6 ms | 2,668.2 ms |
| Current · Idle | 11/12 | 2/12 | 11/12 | 1,303.6 ms | 1,489.4 ms |
| Baseline · Background analysis | 11/12 | 0/12 | 8/12 | 1,401.5 ms | 3,269.5 ms |
| Current · Background analysis | 10/12 | 3/12 | 10/12 | 1,296.1 ms | 1,563.8 ms |
| **Current · Combined** | **21/24** | **5/24** | **21/24** | **1,303.6 ms** | **1,514.9 ms** |

**Completion within two seconds rose from 70.8% to 87.5%. Overall success fell from 91.7% to 87.5%.** The test command allowlist blocked two baseline attempts. Three current attempts timed out during arbitration. Neither version sent duplicate keys. Both used four streams. The comparison covers changes to endpoint detection, stream replacement and arbitration together, so it cannot isolate the benefit of adding streams. Twelve attempts per condition are too few to establish the impact of background work.

| Current version by stage | Samples | P50 | P95 |
| --- | ---: | ---: | ---: |
| Acoustic end → local endpoint | 24 | 804.5 ms | 822.6 ms |
| Local endpoint → transcript selected | 21 | 535.0 ms | 662.4 ms |
| Transcript selected → key received | 21 | 33.3 ms | 52.6 ms |

**Why can a 200 ms threshold take longer?** In the 10 trials that qualified for the shorter threshold, the last frame classified as speech lagged the acoustic end by a median of about 204 ms. By the endpoint, the median accumulated silence was 530 ms. Skylite lowers the threshold only once sufficient recognition evidence arrives. The median time to the endpoint was 735.4 ms in this group, and all 10 attempts succeeded. Of the 14 attempts that kept the 600 ms threshold, 11 succeeded. The groups differed in evidence quality, so the gap cannot establish a causal speedup. [Method and timeout analysis in Chinese](docs/unified-mic-latency.md)

### Background workloads

The current version completed **all four five-part analysis jobs**. Each covered on-device, cloud and hybrid inference, streaming speech recognition and real-time screen understanding. Gemini Live chose `parallel_tasks`, then GPT analyzed the items and synthesized the results. At the end of each of the 12 foreground commands under load, one to three GPT requests were in flight.

| Timing interval | Samples | Median |
| --- | ---: | ---: |
| Gemini Live tool selection and dispatch acceptance | 4 | 2.51 s |
| GPT analysis of one item | 20 | 5.93 s |
| GPT synthesis | 4 | 7.48 s |
| Background job submission to completion | 4 | **24.64 s** |

Jobs took 21.22–26.10 s. Subtasks overlap, so adding the stage medians would give a misleading total. These jobs measured five-part analysis and excluded paper downloads and Word delivery.

### Local OCR target lookup

The benchmark ran on an Intel Core Ultra 7 255H with RapidOCR 3.10.1 and ONNX Runtime 1.24.4. A synthetic 1280 × 720 window contained eight Chinese labels. After warm-up, the benchmark rotated through three cache states, 30 trials each. Timing covers `Index.lookup`, including worker scheduling, recognition, a fresh read of the target crop and validation. All 90 lookups located the “工具栏” (toolbar) label.

| Cache state | Test condition | P50 | P95 |
| --- | --- | ---: | ---: |
| Full scan | No index available | 658.4 ms | 800.6 ms |
| Partial update | Only the lower-right status label changed | 64.5 ms | 77.2 ms |
| Cache hit | Same frame, reuse index and reread the target | **35.3 ms** | **44.1 ms** |

On this fixture, a cache hit saved about **623 ms** at the median compared with a full scan. This in-memory benchmark excludes screen capture, speech, network and mouse input. An independent 90-lookup rerun with the script below produced P50 values of 670.0, 67.8 and 36.3 ms respectively. Screen density, fonts and hardware affect the result.

<details>
<summary>Reproduce the local OCR benchmark</summary>

Run this Python code from the repository root in an environment with the `[vision]` extra and the Windows Microsoft YaHei font. Each row prints the scan mode, sample count, P50 and P95 in milliseconds. The script resets the index to control the initial cache state for each trial.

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

P50 is the sample median. P95 uses the value at position ⌈0.95 × sample count⌉ in ascending order. Speech latency uses successful actions, except the endpoint stage, which includes all attempts. Each individual condition had only 10 or 11 successes, so its P95 equals its maximum. Stage percentiles are calculated independently.

## Offline regression tests

```powershell
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

Offline tests use simulated devices and models. For a live run, correlate `asr_endpoint` and `asr_decision` with the action receipt for the same utterance. Inspect `ocr_scan` and `visual_lookup` for target lookup, and `agent_tool` and `agent_state` for background progress.

[Speech arbitration](openskidive/voice_race.py) · [Delegation](openskidive/delegation.py) · [Local OCR](openskidive/grounding.py) · [Foreground scheduler](openskidive/scheduler.py) · [Background tasks](openskidive/agent_jobs.py) · [Design notes in Chinese](docs/integration-principles.md)

## License

[MIT](LICENSE) © 2026 lzdfc726
