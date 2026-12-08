"""Retries for explicitly idempotent transport operations, never model submission."""
import subprocess
import time


def transient(error):
    if isinstance(error,subprocess.TimeoutExpired):return True
    if not isinstance(error,subprocess.CalledProcessError):return False
    if error.returncode==255:return True
    message=error.stderr or ''
    if isinstance(message,bytes):message=message.decode(errors='replace')
    return any(text in message.lower() for text in ['connection reset','broken pipe','connection timed out','connection closed','no route to host'])


def run(action,record,attempts=6,sleep=time.sleep):
    for attempt in range(1,attempts+1):
        try:return action()
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            retry=transient(error) and attempt<attempts
            stderr=error.stderr or ''
            if isinstance(stderr,bytes):stderr=stderr.decode(errors='replace')
            record(dict(at=time.time(),attempt=attempt,retrying=retry,error=type(error).__name__,
                        detail=str(error),stderr_tail=stderr[-2048:]))
            if not retry:raise
            sleep(min(2**attempt,30))
