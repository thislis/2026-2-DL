"""A single background worker; no Streamlit calls occur on worker threads."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Lock
import time
import uuid

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fma-analysis")


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    request_key: str
    timeout: float = 600
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    message: str = "실행 대기 중"
    result: object = None
    error: str | None = None
    created: float = field(default_factory=time.monotonic)
    cancel_event: Event = field(default_factory=Event, repr=False)
    lock: Lock = field(default_factory=Lock, repr=False)
    future: object = field(default=None, repr=False)

    def checkpoint(self, state, message):
        if self.cancel_event.is_set():
            raise JobCancelled("요청을 취소했습니다.")
        if time.monotonic() - self.created > self.timeout:
            raise TimeoutError("작업 제한 시간을 초과했습니다. 작은 설명 설정으로 다시 실행하세요.")
        with self.lock:
            self.state, self.message = state, message

    def snapshot(self):
        with self.lock:
            return dict(id=self.id, state=self.state, message=self.message, error=self.error,
                        elapsed=time.monotonic() - self.created)

    def cancel(self):
        self.cancel_event.set()
        if self.future and self.future.cancel():
            with self.lock:
                self.state, self.message = "cancelled", "대기 작업을 취소했습니다."


def submit(request_key, function, timeout=600):
    job = Job(request_key=request_key, timeout=timeout)

    def run():
        try:
            job.checkpoint("running", "작업 시작")
            result = function(job)
            job.checkpoint("completing", "결과 정리 중")
            with job.lock:
                job.result = result
                partial = isinstance(result, dict) and result.get("status") in {"partial", "failed"}
                job.state, job.message = ("partial", "일부 설명을 계산하지 못했습니다.") if partial else ("completed", "완료")
        except JobCancelled as exc:
            with job.lock:
                job.state, job.message = "cancelled", str(exc)
        except Exception as exc:
            with job.lock:
                job.state, job.error, job.message = "failed", str(exc), "실행 실패"
    job.future = _EXECUTOR.submit(run)
    return job
