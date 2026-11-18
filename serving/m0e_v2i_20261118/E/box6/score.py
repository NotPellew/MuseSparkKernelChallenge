"""Recompute the diagnostic from all six server logs and three raw Nsight exports."""
import hashlib
import json
import math
from pathlib import Path
import sys

from arm import CHUNKS,N,path_gate,shape_gate
from hardware import platform,p4
from layers import compare
from setup import box,require
from stage_weights import digest
from trace import analyze
from window import window

ORDER = ["warm-stock","trace-stock","warm-B","trace-B","warm-E","trace-E"]


def read(path):
    return json.loads(path.read_bytes())


def check_trial(rec, log, arm, seed, prompts, lower=0):
    require(rec["seed"] == seed and rec["prompt_sha256"] == prompts[str(seed)], "prompt identity")
    require((rec["first_count"],rec["prompt"],rec["cached"],rec["completion"]) == (1,N,0,1), "request result")
    begin,end = rec["log_span"]
    require(lower<=begin<end<=len(log), "request log frame")
    chunks = shape_gate(log[begin:end].decode(errors="replace"), arm)
    require([list(v) for v in chunks] == rec["chunks"], "chunk log mismatch")
    require(math.isfinite(rec["ttft_s"]) and 0<rec["ttft_s"]<=rec["e2e_s"], "client latency")
    a,b = rec["utc_ns"]
    require(0 < a < b and abs((b-a)/1e9-rec["ttft_s"])<.01, "client wall clocks")
    return end


def check_stop(raw, control, seal):
    release=read(raw/"release.json")
    require(release==read(control/"release.json"),"controller and guest receipts differ")
    stop=read(control/"stop.json")
    start=release["start_request_epoch"]
    require(stop["state"]=="STOPPED" and stop["instance_id"]==release["instance_id"]
            and start==stop["start_request_epoch"] and stop["deadline_epoch"]==release["deadline_epoch"]
            and start <= stop["stopped_confirmed_epoch"] <= release["deadline_epoch"] and stop["seal"]==seal,
            "unconfirmed stop or exceeded billing window")
    return {"node_seconds_upper_bound":stop["stopped_confirmed_epoch"]-start,
            "usd_gpu_compute_upper_bound":(stop["stopped_confirmed_epoch"]-start)*8*float(release["provider_max_usd_per_gpu_hour"])/3600}


def evaluate(raw, output):
    require((raw/"order.txt").read_text().splitlines() == ORDER, "arm order")
    receipt = read(raw/"release.json")
    window(receipt,receipt["start_request_epoch"])
    require((raw/"verified-weights.txt").read_text().split() == ["STAGE_SHA256",receipt["stage_sha256"]], "CPU stage identity")
    clock=platform(raw)
    require(list(clock)==list(map(int,(raw/"clock.txt").read_text().split())), "clock readback")
    installed=read(box/"installed.json")
    prompts=read(box/"prompts.sha256.json")
    layers={}
    phases={}
    replay=None
    for entry in ORDER:
        mode,arm=entry.split("-")
        folder=raw/entry
        rec=read(folder/"arm.json")
        require(rec["arm"]==arm and rec["mode"]==mode and read(folder/"sources.json")==installed[arm],entry+" source")
        log=(folder/"server.log").read_bytes()
        path_gate(log.decode(errors="replace"), arm)
        end=check_trial(rec["warm"],log,arm,5300,prompts)
        require(len(rec["trials"])==int(mode=="trace"), entry+" trial inventory")
        if mode=="trace":
            trial,=rec["trials"]
            end=check_trial(trial,log,arm,6201,prompts,end)
            require(receipt["start_request_epoch"]*10**9 <= trial["utc_ns"][0] < trial["utc_ns"][1] <= receipt["body_end_epoch"]*10**9, "trace outside approved window")
            p4(folder/"p4-6201.csv",clock,trial["utc_ns"])
            require((folder/"capture.sha256").read_text().split()==[digest(folder/"request.nsys-rep"),"request.nsys-rep"], "raw report fingerprint")
            dest=output/entry
            phase,marks=analyze(dest/"request.sqlite",dest,arm)
            require(abs(phase["ms"]-1000*trial["ttft_s"]) < max(10,10*trial["ttft_s"]), "client vs NVTX interval")
            phases[arm]=dict(client_ms=1000*trial["ttft_s"],**phase)
            layers[arm]=marks
        if entry=="trace-E":
            replay=rec["replay_status"]
            require(replay in ("COMPLETE","SKIPPED_BUDGET") or replay.startswith("FAILED_"), "E replay disposition")
            expected={"COMPLETE":2,"SKIPPED_BUDGET":0}.get(replay)
            require(len(rec["replay"])==expected if expected is not None else len(rec["replay"])<2,"E replay count")
            for i,r in enumerate(rec["replay"]):
                end=check_trial(r,log,arm,6202+i,prompts,end)
        else:
            require(rec["replay_status"]=="NOT_SCHEDULED" and not rec["replay"], "unexpected replay")
    report=compare(layers["B"],layers["E"])
    if replay.startswith("FAILED_"):
        report["layer_comparison"]=report["verdict"]
        report["verdict"]="E_REPLAY_FAILED"
    report["E_short_replay"]=replay
    report["phase"]=phases
    return report


if __name__=="__main__":
    out=Path(sys.argv[2])
    cost=check_stop(Path(sys.argv[1]),Path(sys.argv[3]),sys.argv[4])
    result=evaluate(Path(sys.argv[1]),out)
    result["provider"]=cost
    with (out/"decision.json").open("x") as fp:
        json.dump(result,fp,indent=2)
    print("M0E6 DIAGNOSTIC",result["verdict"],"B/E",result["B_over_E"],"short replay",result["E_short_replay"])

