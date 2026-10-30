#!/usr/bin/env python3
"""rehearse.py's requests against the judge image's OWN SGLang API code, CPU only (no GPU, no server).

  docker run --rm -v $PWD:/work:ro -w /work lmsysorg/sglang:dev-muse-spark-open \
      python3 serving/rehearsal_2026-10-30/image_api_check.py            # prints IMAGE_API OK|BAD n
Uses the image's installed sglang (no PYTHONPATH); its API code is identical to serving/sglang (diff -rq, 10-29).
  1. /generate: rehearse.generate_payload (with and without logprobs) passes the route's own 400 gate
     (entrypoints.api_contract.generate_contract_error) and builds a GenerateReqInput + SamplingParams; malformed
     bodies are rejected (the gate is live; unknown fields are accepted, which is printed as info).
  2. /start_profile: rehearse.profile_payload builds a ProfileReq (msgspec, kw-only: an unknown field raises).
  3. /flush_cache: the image's SchedulerFlushWrapper with a busy scheduler: timeout 0 answers success=False (the
     0673 HTTP 400); timeout > 0 defers, then answers success=True once idle (rehearse.flush_cache's ?timeout=);
     the route really takes a `timeout` query parameter.
"""
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rehearse  # noqa: E402

bad = 0


def check(label, cond, info=""):
    global bad
    bad += not cond
    print(f"  {'ok ' if cond else 'BAD'} {label}" + (f": {info}" if info and not cond else ""), flush=True)


import sglang  # noqa: E402

print("sglang", sglang.__file__)
from sglang.srt.entrypoints.api_contract import generate_contract_error  # noqa: E402
from sglang.srt.managers.io_struct import FlushCacheReqInput, FlushCacheReqOutput, GenerateReqInput, ProfileReq  # noqa: E402
from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

prompt = list(range(100, 2148))
for logprob in (False, True):
    body = rehearse.generate_payload(prompt, 220, logprob)
    err = generate_contract_error(body)
    check(f"generate_contract_error(payload, logprob={logprob}) is None", err is None, err)
    try:
        obj = GenerateReqInput(**body)
        obj.normalize_batch_and_arguments()
        sp = SamplingParams(**body["sampling_params"])
        sp.verify(202048)
        check(f"GenerateReqInput + SamplingParams.verify (logprob={logprob})", obj.stream and obj.return_logprob == logprob)
    except Exception as exc:  # noqa: BLE001
        check(f"GenerateReqInput + SamplingParams.verify (logprob={logprob})", False, f"{type(exc).__name__}: {exc}")
for label, broken in (("return_logprob as a string", dict(rehearse.generate_payload(prompt, 220, True), return_logprob="yes")),
                      ("input_ids as a string", dict(rehearse.generate_payload(prompt, 220, True), input_ids="1 2 3"))):
    err = generate_contract_error(broken)
    check(f"contract rejects {label}", err is not None, "accepted")
    print(f"      -> {str(err)[:140]}")
# MEASURED 2026-10-30: the contract does NOT reject unknown top-level fields, so a misspelled field would be ignored,
# not refused; rehearse.py only sends the fields above.
print(f"  info: unknown top-level field -> {generate_contract_error(dict(rehearse.generate_payload(prompt, 220, True), bogus_field=1))!r}")

try:
    ProfileReq(**rehearse.profile_payload("/tmp/prof", "ourswgs_p0_c16"))
    check("ProfileReq(**profile_payload)", True)
except Exception as exc:  # noqa: BLE001
    check("ProfileReq(**profile_payload)", False, f"{type(exc).__name__}: {exc}")


class Chan:
    def __init__(self):
        self.sent = []

    def send_output(self, out, req):
        self.sent.append(out)


state = {"idle": False, "flushed": 0}


def flush():
    if state["idle"]:
        state["flushed"] += 1
        return True
    return False  # Scheduler.flush_cache: "Cache not flushed because there are pending requests"


chan = Chan()
w = SchedulerFlushWrapper(flush_cache=flush, is_fully_idle=lambda: state["idle"],
                          ipc_channels=type("IPC", (), {"send_to_tokenizer": chan})())
r0 = w.handle(FlushCacheReqInput(timeout_s=0.0))
check("busy + timeout 0 -> success False (the 0673 400)", isinstance(r0, FlushCacheReqOutput) and r0.success is False)
r1 = w.handle(FlushCacheReqInput(timeout_s=float(rehearse.FLUSH_WAIT_S)))
check("busy + timeout -> deferred (no immediate answer)", r1 is None)
w.check_pending()
check("still busy -> still pending", not chan.sent)
state["idle"] = True
w.check_pending()
check("idle -> deferred flush answers success True", len(chan.sent) == 1 and chan.sent[0].success is True and state["flushed"] == 1)
from sglang.srt.entrypoints import http_server  # noqa: E402

sig = inspect.signature(http_server.flush_cache)
check("route /flush_cache takes a `timeout` query parameter", "timeout" in sig.parameters, str(sig))
src = inspect.getsource(rehearse.flush_cache)
check("rehearse.flush_cache sends ?timeout=", "?timeout=" in src)
print("IMAGE_API", "OK" if bad == 0 else f"BAD {bad}")
sys.exit(1 if bad else 0)
