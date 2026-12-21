"""Optional Windows speech grammar. The only output is a keyword ID and score.

Use the OS recognizer on a copy of the current utterance, never another
microphone. Keep COM work and dictation decoding off both audio threads.
"""
import asyncio
import base64
import os
import subprocess
from pathlib import Path

from .command_library import ENTRIES


BOARD_WORDS = tuple(prefix + key for prefix in ("向", "往", "") for key in "左右上下")
# Keep the independent, high-confidence vocabulary small. Extra phrases
# may only corroborate a network direction on the same board.
BOARD_CUES = tuple(word for entry in ENTRIES if entry.scope == "board" and entry.kind == "direction"
                   for word in entry.aliases if word.startswith(("向", "往"))
                   and word[2:] in ("走", "移一下", "移动", "边", "走一步"))
WORDS = BOARD_WORDS + ("向上滚动", "向下滚动", "停止", "停", "取消", "暂停") + BOARD_CUES
# Dictation is a competing hypothesis in the second pass. Only the matching
# keyword ID and scores leave the child. No recognized phrase is logged.
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new(
    [Globalization.CultureInfo]::GetCultureInfo('zh-CN'))
$words = [string[]]@(__WORDS__)
$g = [System.Speech.Recognition.GrammarBuilder]::new()
$g.Culture = $engine.RecognizerInfo.Culture
$g.Append([System.Speech.Recognition.Choices]::new($words))
$grammar = [System.Speech.Recognition.Grammar]::new($g)
$engine.LoadGrammar($grammar)
$other = [System.Speech.Recognition.DictationGrammar]::new()
$engine.LoadGrammar($other)
$other.Enabled = $false
$engine.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(100)
$engine.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromMilliseconds(160)
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
[Console]::WriteLine('ready')
while ($null -ne ($line = [Console]::ReadLine())) {
    $stream = [IO.MemoryStream]::new([Convert]::FromBase64String($line))
    try {
        $engine.SetInputToAudioStream($stream, $format)
        $r = $engine.Recognize([TimeSpan]::FromSeconds(1))
        $result = '-1 0 0'
        if ($r -and $r.Grammar -eq $grammar -and
            $r.Audio.AudioPosition.TotalMilliseconds -le 350 -and
            ($r.Audio.AudioPosition + $r.Audio.Duration).TotalMilliseconds -ge ($stream.Length/32-390)) {
            $engine.SetInputToNull()
            $other.Enabled = $true
            $stream.Position = 0
            $engine.SetInputToAudioStream($stream, $format)
            $check = $engine.Recognize([TimeSpan]::FromSeconds(1))
            if ($check -and $check.Grammar -eq $grammar -and $r.Text -eq $check.Text) {
                $index = [Array]::IndexOf($words, $r.Text)
                $result = "$index $([int]($r.Confidence*1000)) $([int]($check.Confidence*1000))"
            }
            $engine.SetInputToNull()
            $other.Enabled = $false
        }
        [Console]::WriteLine($result)
    } finally {
        $engine.SetInputToNull()
        $stream.Dispose()
    }
}
$engine.Dispose()
""".replace("__WORDS__", ",".join(repr(word) for word in WORDS))


class LocalSpeech:
    def __init__(self, log):
        self.log = log
        self.proc = None
        self.idle = False

    async def warm(self):
        if os.name != "nt":
            return
        try:
            path = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            self.proc = await asyncio.create_subprocess_exec(
                str(path), "-NoProfile", "-NonInteractive", "-Command", SCRIPT,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW)
            async with asyncio.timeout(6):
                if (await self.proc.stdout.readline()).strip() != b"ready":
                    raise RuntimeError("grammar unavailable")
                await self._decode(bytes(8000))  # initialize the engine before the first command
            self.idle = True
            self.log.write("local_speech", dict(status="ready"))
        except Exception as exc:
            self.log.write("local_speech", dict(status=type(exc).__name__))
            await self.close()

    async def _decode(self, pcm):
        self.proc.stdin.write(base64.b64encode(pcm + bytes(9600)) + b"\n")
        await self.proc.stdin.drain()
        index, score, check = map(int, (await self.proc.stdout.readline()).split())
        return (WORDS[index] if 0 <= index < len(WORDS) else "", score, check)

    async def recognize(self, pcm):
        if not self.idle:
            return "", 0, 0
        self.idle = False
        try:
            async with asyncio.timeout(.65):
                result = await self._decode(pcm)
            self.idle = True
            return result
        except Exception as exc:
            self.log.write("local_speech", dict(status=type(exc).__name__))
            await self.close()
            return "", 0, 0

    async def close(self):
        self.idle = False
        proc, self.proc = self.proc, None
        if proc:
            proc.stdin.close()
            try:
                async with asyncio.timeout(.4):
                    await proc.wait()
            except TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()
