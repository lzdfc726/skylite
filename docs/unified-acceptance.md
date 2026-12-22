# 整合版离线验收

## 短口令回放

使用三个目录各自的调度器、语音仲裁和模拟桌面。每版先预热一次，再回放 30 次。使用同一个 Python 环境。分位数取最近秩，单位为毫秒。

| 版本 | 首次动作 P50 | 首次动作 P95 | 仲裁结束 P50 | 仲裁结束 P95 | 触及等待上限 |
|---|---:|---:|---:|---:|---:|
| Phase 1+2 | 14.5 | 15.9 | 14.9 | 17.3 | 0/30 |
| Phase 3 | 14.9 | 16.7 | 326.4 | 331.5 | 30/30 |
| Skylite | 14.3 | 16.4 | 14.7 | 16.9 | 0/30 |

三版均每轮仅记录一次向左按键。此场景中 Phase 3 已经能流式发出首次动作，但仍会等到短指令超时才结束仲裁。整合版保留 Phase 1+2 的提前结束规则。这组数据支持仲裁等待缩短的结论，不足以证明真实语音的首次动作更快。

计时从模拟断句开始。A、B 通道请求等待 5 ms 后交付“向左”和“左”，C 通道只给出“像左”后阻塞，D 通道给出“嗯”。首次动作取模拟设备上的按键事件，仲裁结束取本轮 Race.process 返回时刻。调度器和系统定时器会引入抖动。未计入麦克风、真实断句、云端转写、操作系统注入和画面响应。

## 复测

在整合版根目录打开 PowerShell。原版按同级目录名查找，整个过程使用内存中的模拟设备。

```powershell
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = "..\openskidive-phase3\.venv\Scripts\python.exe" }
foreach ($version in "phase12", "phase3", "unified") {
    & $python -B -X utf8 tests/replay_unified_latency.py --version $version --trials 30
}
& $python -B -X utf8 -m pytest -p no:cacheprovider -q -W error
```

[跨版本行为用例](../tests/test_unified.py)覆盖前后台并发、停止与改版、目标冲突、预取失效、会议与年份的来源核验。模拟测试未接入在线模型、真实麦克风或用户桌面。另见[空闲与后台负载下的麦克风实测](unified-mic-latency.md)。
