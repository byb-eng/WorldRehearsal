"""Queue shared resident SAM admission instead of failing on normal contention."""
import fcntl
import os
import time


def install():
    from append_only_v2 import segment_observation
    class AdmissionLocks:
        def __getattr__(self,key):return getattr(fcntl,key)
        def flock(self,file,operation):
            fd=file if isinstance(file,int) else file.fileno()
            path=os.readlink('/proc/self/fd/'+str(fd))
            if operation==(fcntl.LOCK_EX|fcntl.LOCK_NB) and path.startswith('/tmp/inductivewm_static_sam_'):
                deadline=time.monotonic()+1800
                while True:
                    try:return fcntl.flock(file,operation)
                    except BlockingIOError:
                        if time.monotonic()>=deadline:raise TimeoutError('Resident SAM admission remained busy for 1800 seconds')
                        time.sleep(1)
            return fcntl.flock(file,operation)
    segment_observation.fcntl=AdmissionLocks()
