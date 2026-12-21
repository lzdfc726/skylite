"""Offline short-command replay against one local source tree. No API or real input."""
import argparse
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("phase12", "phase3", "unified"), default="unified")
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    root = Path(__file__).resolve().parents[1]
    if args.version != "unified":
        root = root.with_name("openskidive-" + args.version)
    if not (root / "tests/test_board_latency.py").is_file():
        parser.error(f"Missing test fixture in {root}")
    sys.path[:0] = [str(root / "tests"), str(root)]
    import openskidive
    import test_board_latency as fixture
    from openskidive.metrics import clock
    from openskidive.voice_race import LANES, Race
    if Path(openskidive.__file__).resolve().parent != (root / "openskidive").resolve():
        raise RuntimeError("Unexpected package path")

    async def trial():
        ctrl, device, utterance, _ = fixture.setup()
        race = Race(ctrl.voice, None, None)
        utterance.ended.set()

        async def exchange(channel, lane, speech, frames, results):
            if lane is LANES[2]:
                results.put_nowait((lane, "像左", False, None))
                await asyncio.Future()
            elif lane is LANES[3]:
                results.put_nowait((lane, "嗯", True, clock()))
            else:
                await asyncio.sleep(.005)
                results.put_nowait((lane, "向左" if lane is LANES[0] else "左", True, clock()))

        race.exchange = exchange
        async with fixture.running(ctrl):
            utterance.sent = utterance.endpoint = clock()
            await asyncio.wait_for(race.process(utterance), 1.2)
            settled = clock()
            await fixture.until(ctrl.done.is_set)
            if fixture.keys(device) != ["left"] or ctrl.voice.pending or device.requests:
                raise RuntimeError("Expected one left key, no outstanding speech and no model call")
            event, = [v for k, v in device.logs if k == "asr_decision"]
            return ((device.events[0][-1] - utterance.endpoint) * 1000,
                    (settled - utterance.endpoint) * 1000, int(event["board_deadline"]))

    async def measure():
        await trial()  # Exclude first-use initialization.
        return [await trial() for _ in range(args.trials)]

    with redirect_stdout(StringIO()):
        rows = asyncio.run(measure())

    def stats(i):
        values = sorted(row[i] for row in rows)
        return {f"p{int(q * 100)}": round(values[math.ceil(q * len(values)) - 1], 1)
                for q in (.50, .95)}

    print(json.dumps(dict(version=args.version, trials=len(rows), dispatch_ms=stats(0),
                          settled_ms=stats(1), deadlines=sum(row[2] for row in rows))))


if __name__ == "__main__":
    main()
