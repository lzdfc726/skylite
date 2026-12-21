"""Opt-in UIA smoke test with a private WPF fixture. No microphone, network or OS input events."""
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import uuid


# A private, transparent, nonactivating test window. The fixture accepts buttons only in order.
FIXTURE = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework
$window = New-Object System.Windows.Window
$window.Title = 'FIXTURE_TITLE'
$window.Width = 300
$window.Height = 230
$window.WindowStyle = 'None'
$window.AllowsTransparency = $true
$window.ShowInTaskbar = $false
$window.ShowActivated = $false
$window.IsHitTestVisible = $false
$window.Opacity = 0
$panel = New-Object System.Windows.Controls.StackPanel
$window.Content = $panel
function Add-ProbeElement($element, $identifier, $label) {
    [System.Windows.Automation.AutomationProperties]::SetAutomationId($element, $identifier)
    [System.Windows.Automation.AutomationProperties]::SetName($element, $label)
    $element.Height = 35
    [void]$panel.Children.Add($element)
}
$display = New-Object System.Windows.Controls.TextBlock
$expression = New-Object System.Windows.Controls.TextBlock
Add-ProbeElement $display 'CalculatorResults' 'Display is 0'
Add-ProbeElement $expression 'CalculatorExpression' 'Expression'
$script:keys = ''
foreach ($item in @(@('num1Button','1'),@('plusButton','+'),@('equalButton','='))) {
    $button = New-Object System.Windows.Controls.Button
    $button.Content = $item[1]
    Add-ProbeElement $button $item[0] $item[1]
    $button.Add_Click({
        $script:keys += $this.Content
        switch ($script:keys) {
            '1' {[System.Windows.Automation.AutomationProperties]::SetName($display,'Display is 1')}
            '1+' {[System.Windows.Automation.AutomationProperties]::SetName($expression,'Expression is 1 plus')}
            '1+1' {[System.Windows.Automation.AutomationProperties]::SetName($display,'Display is 1')}
            '1+1=' {
                [System.Windows.Automation.AutomationProperties]::SetName($display,'Display is 2')
                [System.Windows.Automation.AutomationProperties]::SetName($expression,'Expression is 1 plus 1 equals')
                [Console]::WriteLine($script:keys)
                $timer.Stop()
                $timer.Interval = [TimeSpan]::FromMilliseconds(600)
                $timer.Start()
            }
        }
    })
}
$timer = New-Object Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromSeconds(12)
$timer.Add_Tick({$timer.Stop(); $window.Close()})
$window.Show()
$helper = New-Object System.Windows.Interop.WindowInteropHelper($window)
[Console]::WriteLine([string]$helper.Handle)
$window.Add_Closed({[Windows.Threading.Dispatcher]::ExitAllFrames()})
$timer.Start()
[Windows.Threading.Dispatcher]::Run()
"""


async def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from test_general_tasks import replay
    from test_live_voice import sample
    from test_scheduler import running
    from openskidive import calculator_ui as calc, winapps, browser

    title = "VoiceCalc-" + uuid.uuid4().hex
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    code = FIXTURE.replace("FIXTURE_TITLE", title)
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith("API_KEY")}
    with subprocess.Popen([powershell, "-NoProfile", "-NonInteractive", "-Sta", "-Command", code],
                          stdout=subprocess.PIPE, text=True, env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW) as child:
        try:
            hwnd = int(child.stdout.readline())
            def owned():
                return (child.poll() is None and winapps._pid(hwnd) == child.pid and
                        winapps.title(hwnd) == title)
            if not owned():
                raise RuntimeError("The test can only operate on its own private fixture")
            s, r = replay([], timeout=5)
            r.window = hwnd
            def drive(turn, plan, current):
                if not owned():
                    raise RuntimeError("Fixture changed")
                with browser._automation() as (m, api):
                    panel = calc.Panel(m, api, hwnd)
                    return calc._drive(panel, plan, turn, lambda: owned() and current())

            async def calculate(turn, plan, current, alive, deadline):
                answer = await asyncio.to_thread(drive, turn, plan, current)
                assert answer == "2"
                return "verified", answer

            r.calculate = calculate
            async with running(s):
                s.voice.final(sample(s), "计算一加一")
                async with asyncio.timeout(6):
                    while s.current is None or not s.done.is_set():
                        await asyncio.sleep(.01)
                t = s.current
                print(t.name, t.status, t.steps, "steps", len(r.requests), "model calls")
                assert t.status == "verified" and t.steps == 4 and not r.requests
                assert child.communicate(timeout=3)[0].strip() == "1+1="
                print("Verified 1 + 1 = 2 through real Windows UI Automation on the private fixture.")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=3)


if __name__ == "__main__":
    asyncio.run(main())
