"""Observation types the readers produce and the table builder consumes."""
from dataclasses import dataclass, field


@dataclass
class KernelObs:
    name: str                      # full kernel name as in the source
    pos: int                       # position in the replay (-1 if the source has no order)
    dur_us: float                  # node duration (overlaps PDL predecessors)
    excl_a_us: float = None        # exclusive time, overlap credited to the PREDECESSOR (rule A)
    excl_b_us: float = None        # exclusive time, overlap credited to the SUCCESSOR (rule B)
    overlap_us: float = None       # time inside the predecessor's window
    gap_before_us: float = None    # idle time between the previous kernel's end and this start (0 if overlapped)
    grid: int = None
    calls: int = 1
    source: str = ""               # file (and pass) the numbers came from
    pass_name: str = ""            # clean | nsys | profile | ncu
    note: str = ""


@dataclass
class ShapeObs:
    candidate: str
    problem: str
    case: dict                     # shape descriptor (floors.py case + 'load')
    kernels: list                  # [KernelObs] in replay order where known
    span_us: float = None          # first kernel start -> last kernel end (nsys replay span, median)
    n_replays: int = 0
    clean_event_us: float = None   # CUDA-graph event timing of the whole call (clean pass), if available
    clean_event_src: str = ""
    judge_median_us: float = None
    judge_sol_us: float = None
    smi: dict = field(default_factory=dict)       # busy-only clock, SW-cap fraction, ...
    notes: list = field(default_factory=list)
    source: str = ""
    pass_name: str = ""            # what the kernel numbers are: nsys | profile


@dataclass
class PhaseObs:
    candidate: str
    problem: str
    case: dict
    kernel_role: str               # the kernel this phase lives in (role from roles.py)
    phase: str
    us: float = None               # phase duration, us (None when only a share is known)
    share: float = None            # fraction of the kernel's samples/time (ncu PC sampling)
    method: str = "stamps"         # stamps | ncu_share | nsys | causal
    source: str = ""
    pass_name: str = ""
    note: str = ""
    order: int = 0
    floor_frac: dict = None        # {"bytes": f, "flops": f}: share of the kernel's floor this phase carries (None = 0)
    kernel_clean_us: float = None  # the clean kernel time the stamps belong to (for the 'unattributed' remainder)
    kernel_pos: int = None         # replay position (KernelObs.pos) of the kernel this phase lives in; None = first kernel of the role
    stall_reason: bool = False     # a stall-reason slice (any PC), independent of the opcode-phase slicing (does not partition with it)
