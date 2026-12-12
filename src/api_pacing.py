"""Share the synthetic pipeline's Routerlink request quota across processes."""

import fcntl
from pathlib import Path
from time import sleep, time


STATE = Path('/tmp/mind-reader-synthetic-api-pacing')


def wait_for_slot():
    with STATE.open('a+') as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        slot = max(time(), float(state.read() or 0))
        state.seek(0)
        state.truncate()
        state.write(str(slot + 60 / 500))
    sleep(max(0, slot - time()))
