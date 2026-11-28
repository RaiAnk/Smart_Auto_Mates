"""
guard.py : keep the machine alive while the pipeline runs.

WHY     The laptop this was written on powers itself off under sustained full
        load.  So the pipeline never asks for everything at once, and it stops
        and waits when the machine is hot.
WHAT    1. thread guard : pin the process to a few CPUs, lower its priority,
                          cap the thread pools of numpy / BLAS / our C++ library
        2. thermal guard: pause at 96 C, resume only at 71 C (two limits, so it
                          does not flip on and off around one number)
        3. pacing       : work 15 s, rest 10 s

Every step calls  guard.check("what I am about to do")  between units of work.
Switch everything off with  PIPELINE_GUARD=0  on a machine that does not need it.
"""
import os
import subprocess
import sys
import time

ON = os.environ.get("PIPELINE_GUARD", "1") != "0"            # master switch
PAUSE_C = float(os.environ.get("PIPELINE_PAUSE_C", 96))      # stop working at or above this
RESUME_C = float(os.environ.get("PIPELINE_RESUME_C", 71))    # start again at or below this
CORES = int(os.environ.get("PIPELINE_CORES", 4))             # logical CPUs we allow ourselves
WORK_S = float(os.environ.get("PIPELINE_WORK_S", 15))        # seconds of work per burst
REST_S = float(os.environ.get("PIPELINE_REST_S", 10))        # seconds of rest after a burst
THREADS = max(1, min(CORES, 2))                              # threads for the C++ library

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)      # do not flash a console on Windows
_state = dict(applied=False, last_read=0.0, temps={}, burst_start=None,
              pauses=0, paused_s=0.0, rests=0, rested_s=0.0, told=False)


def setup():
    """Thread guard.  Call once, BEFORE numpy is imported (thread pools read these at import)."""
    if not ON or _state["applied"]:
        return
    _state["applied"] = True
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(THREADS))             # numeric libraries: few threads
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            me = ctypes.c_void_p(k.GetCurrentProcess())
            k.SetPriorityClass(me, 0x00004000)               # BELOW_NORMAL: the desktop stays responsive
            total = os.cpu_count() or 1
            if 0 < CORES < total <= 64:
                mask = sum(1 << i for i in range(total - CORES, total))   # the LAST cpus: efficiency cores on Intel hybrids
                k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                k.SetProcessAffinityMask(me, mask)           # children inherit this
        else:
            os.nice(5)
            if hasattr(os, "sched_setaffinity"):
                total = os.cpu_count() or 1
                os.sched_setaffinity(0, set(range(max(0, total - CORES), total)))
    except Exception as err:                                 # a guard must never break the work
        print(f"[guard] could not pin the process: {err}", file=sys.stderr)


def read_temps():
    """Hottest readable sensors, in Celsius.  Missing sensors are simply left out."""
    out = {}
    try:                                                     # GPU die: reliable
        txt = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW).stdout
        vals = [float(x) for x in txt.split() if x.replace(".", "", 1).isdigit()]
        if vals:
            out["gpu"] = max(vals)
    except Exception:
        pass
    try:                                                     # ACPI zone: often a chassis sensor, NOT the CPU cores
        if os.name == "nt":
            txt = subprocess.run(["typeperf", r"\Thermal Zone Information(*)\Temperature", "-sc", "1"],
                                 capture_output=True, text=True, timeout=8, creationflags=_NO_WINDOW).stdout
            for line in txt.splitlines():
                cells = [c.strip().strip('"') for c in line.split(",")]
                if len(cells) > 1 and cells[0][:1].isdigit():
                    for c in cells[1:]:
                        try:
                            v = float(c) - 273.15            # the counter is in kelvin
                        except ValueError:
                            continue
                        if -20 < v < 150:
                            out["zone"] = max(out.get("zone", -99), v)
        else:
            base = "/sys/class/thermal"
            for z in os.listdir(base):
                p = os.path.join(base, z, "temp")
                if os.path.exists(p):
                    out["zone"] = max(out.get("zone", -99), float(open(p).read()) / 1000.0)
    except Exception:
        pass
    return out


def step(state, temp, pause=PAUSE_C, resume=RESUME_C):
    """One sensor reading -> next state.  'running' or 'paused'."""
    if state == "running":
        return "paused" if temp >= pause else "running"      # hot: stop
    return "running" if temp <= resume else "paused"         # paused: wait until properly cool


def check(label=""):
    """Call between units of work.  Returns straight away when cool and not due a rest."""
    if not ON:
        return
    now = time.monotonic()
    if now - _state["last_read"] > 2.0:                      # reading sensors costs time: at most every 2 s
        _state["temps"] = read_temps()
        _state["last_read"] = time.monotonic()
    temps = _state["temps"]
    if not _state["told"]:
        _state["told"] = True
        seen = ", ".join(f"{k} {v:.0f} C" for k, v in temps.items()) or "no sensor readable"
        print(f"[guard] on: pause {PAUSE_C:.0f} C, resume {RESUME_C:.0f} C, {CORES} cpus, "
              f"{WORK_S:.0f}s work / {REST_S:.0f}s rest ({seen}; CPU core temperature is not readable here)")
    hot = max(temps.values()) if temps else None
    if hot is not None and step("running", hot) == "paused":           # ---- thermal pause
        t0 = time.monotonic()
        _state["pauses"] += 1
        print(f"[guard] {hot:.0f} C: pausing before {label or 'next unit'} until {RESUME_C:.0f} C", flush=True)
        while True:
            time.sleep(5)
            temps = read_temps()
            hot = max(temps.values()) if temps else None
            if hot is None or step("paused", hot) == "running":
                break
        _state["paused_s"] += time.monotonic() - t0
        _state["burst_start"] = time.monotonic()             # a pause is a rest
        print(f"[guard] resumed after {time.monotonic() - t0:.0f} s", flush=True)
        return
    if WORK_S > 0 and REST_S > 0:                            # ---- pacing
        if _state["burst_start"] is None:
            _state["burst_start"] = now
        elif now - _state["burst_start"] >= WORK_S:
            time.sleep(REST_S)
            _state["rests"] += 1
            _state["rested_s"] += REST_S
            _state["burst_start"] = time.monotonic()


def idle_seconds():
    """Time spent paused or resting so far (so timings can report real work)."""
    return _state["paused_s"] + _state["rested_s"]


def report():
    return dict(on=ON, pause_c=PAUSE_C, resume_c=RESUME_C, cores=CORES, threads=THREADS,
                pauses=_state["pauses"], paused_s=round(_state["paused_s"], 1),
                rests=_state["rests"], rested_s=round(_state["rested_s"], 1), last=_state["temps"])
