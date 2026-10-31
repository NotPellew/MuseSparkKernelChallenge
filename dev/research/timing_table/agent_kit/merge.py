#!/usr/bin/env python3
"""merge.py - mechanical validator + merger of the blind reviewers' answers to the frozen timing-table prompt (agent_kit/PROMPT.md, md5 341e38fb).

  python3 merge.py validate ANSWERS.json --table <problem>_agent.csv [--numeric N.csv] [--root DIR] [--strict] [--json]
  python3 merge.py merge [label=]A1.json [label=]A2.json ... --table <problem>_agent.csv [--out DIR] [--min-valid 2] [--strict]

validate  checks ONE reviewer's JSON list row by row against the prompt's rules and output schema; prints VALID / INVALID + reasons per row (exit 1 if any
          row or the file is invalid).  It never judges whether an explanation is TRUE; it checks form, evidence class and that every cited number exists.
merge     validates every answers file, then per row compares only the VALID answers:
            CONFIRMED  >= --min-valid (default 2) valid answers, ALL agree on why_kind + needed + cut_kind, and none has confidence `low`
            DISAGREE   otherwise with >= 2 valid answers (a difference, or a `low` confidence); each reviewer's why_lost / mechanism / falsifier is listed
            UNCONFIRMED  exactly one valid answer (nothing to agree with); NO_VALID  no valid answer
          NEVER a majority vote: 2 of 3 agreeing is DISAGREE.  Writes merged_<table>.md + merged_<table>.json (<table> = agent csv name without `_agent.csv`)
          into --out (default: the directory of the first answers file).

Rules checked per row (PROMPT.md rule numbers; MEASURED = read from the table, CLAIMED = my reading where the prompt leaves room, marked [reading]):
  file     JSON list (a ```json fence around it is tolerated, any other prose is not); non-H200 stop rule: a table with `LOCAL` / `SYNTHETIC` in the candidate
           column is answered ONLY by [{"error": "non-H200 table"}] (anything else is invalid), an H200 table must not be answered with it
  rows     one element per agent-table row, in table order (element i has row == i); row_key (row_kind, problem, candidate, op_type, role, phase, shape) equals the
           csv row; table_md5 equals the md5 of the --table file; all schema keys present with the right types and enums
  R0       est_us is a number or JSON null (the string "null" is invalid); a non-null est_us needs est_status claimed|measured; est_status `measured` needs a
           causal arm in `evidence`
  R1       every number in why_lost / mechanism / needed_reason / how_to_cut / est_basis is also an entry of `numbers` (value equal, or equal after rounding the
           entry to the text's decimals; sign ignored); every `numbers` entry is looked up at (source, locator): a miss = row invalid.  Exempt in the text: numbers
           glued to identifiers (fp8, E4M3, k2, <2>), file:line refs, dates, list markers, "rule 4"/"section 2"/"step 3", integers that are part of the row's own
           shape / role / candidate name ("decode 32") [reading]
  R2       why_kind measured needs >= 1 evidence entry with method stamps|causal|ablation|bytes_only|compute_only|barrier_removed|kernel_removed whose source is not an
           ncu-share file (phase_*.csv, ft_phase, *_p3.csv, ncu_share); ncu_share / nsys / other alone is invalid
  R3       why_kind untested_hypothesis needs a falsifier naming a causal arm (ablation, bytes-only, compute-only, barrier removed, kernel removed, stamps, causal)
           AND an expected time (a number with us / µs); "ncu shows stall X drop" alone is not a falsifier
  R4       share-only row (any cell of the csv row contains `share only` or `ncu-proportion x clean time`): est_us must be null and needed != cuttable unless a
           causal arm is in `evidence` [reading: "on that basis alone"]
  R5       at_floor needs the row's achievable ratio <= 1.05; [reading] the row's ratio = median of `excess_ratio_achievable` over the matching numeric-table rows
           (GROUP: same problem/candidate/op_type/role/phase; SHAPE: + shape and kernel), the same definition as the csv's `ratio_nom_median`; if achievable_basis is
           PLACEHOLDER also ratio_nom_median <= 1.05; forbidden when floor_kinds contains `none` (ceiling only)
  R6       if time_moved_shapes / moved_to_from is set, time_moves_to must be non-empty; `nowhere` alone is invalid (needs a sentence why) [form check only]
  R7       rule_risk is `none` or `rule-break: <which>` (a size = a number is expected; its absence is a warning).  Quoting TASK.md "Rules" lines verbatim is NOT checked.

Locator grammar (the prompt only says "column@shape, csv row, or json path"; this is how it is read):
  csv      the csv header as written (agent csv: `us@decode 32 full`), or `column@shape` (shape = full shape text, or the `<load> <layer>` label), optional
           clauses separated by `;` or `|`: `row=N` (0-based data row, header not counted), `row_id=<id>`, `<header>=<value>` filters.  Without a row clause:
           agent csv -> the answer's own row; numeric / shape_totals csv -> the rows with the same identity as the answer's row, then (weak, a warning) any row.
  json     a path of keys / [i] (`$.bs=1 ep8 load=decode 1.sol_ns`, `a/b/0/c`); keys may contain spaces and dots
  other    `line N` / `L N` / `lines a-b`; without it the whole file is searched (weak, a warning)
  Hits through a weak (any-row / whole-file) match are accepted with a warning; `--strict` turns them into misses.
Source files resolve against the cwd, the repo root, the table's directory, then by file name below h200/results, dev/research, problems, dev/kb, h200/candidates
(unique name or unique path suffix); nothing outside the repo and the table's directory is read.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
try:
    from tt import roles as _roles           # parse_label: shape text -> load / layer (for the `<load> <layer>` shape labels)
except Exception:                             # pragma: no cover - the validator still works with full shape texts
    _roles = None

PROMPT_MD5 = "341e38fb"
ROW_KEY_FIELDS = ("row_kind", "problem", "candidate", "op_type", "role", "phase", "shape")
KEYS = ("table_md5", "row", "row_key", "mechanism", "why_lost", "why_kind", "evidence", "falsifier", "needed", "needed_reason", "how_to_cut", "cut_kind",
        "est_us", "est_status", "est_basis", "numbers", "time_moves_to", "rule_risk", "confidence")
TEXT_KEYS = ("mechanism", "why_lost", "falsifier", "needed_reason", "how_to_cut", "est_basis", "time_moves_to", "rule_risk")
R1_FIELDS = ("why_lost", "mechanism", "needed_reason", "how_to_cut", "est_basis")
WHY_KINDS = ("at_floor", "measured", "untested_hypothesis")
NEEDED = ("needed", "cuttable", "unknown")
CUT_KINDS = ("fewer_bytes", "fewer_flops", "overlap_hide", "fuse_fewer_launches", "tile_occupancy", "sync_removal", "layout_repack", "none", "other")
EST_STATUS = ("claimed", "measured", None)
CONFIDENCE = ("low", "medium", "high")
METHODS = ("stamps", "causal", "ablation", "bytes_only", "compute_only", "barrier_removed", "kernel_removed", "nsys", "ncu_share", "other")
CAUSAL = ("stamps", "causal", "ablation", "bytes_only", "compute_only", "barrier_removed", "kernel_removed")
NCU_SOURCE = re.compile(r"(^|/)phase_[^/]*\.csv$|ncu_share|ft_phase|_p3\.csv|/p3/|SourceCounters", re.I)
SHARE_ONLY = re.compile(r"share only|ncu-proportion x clean time", re.I)
FALSIFIER_ARM = re.compile(r"ablat|bytes[-_ ]?only|compute[-_ ]?only|barrier[-_ ]?remov|remov\w*\s+(?:the\s+)?barrier|kernel[-_ ]?remov|remov\w*\s+(?:the\s+)?kernel|stamp|causal", re.I)
FALSIFIER_US = re.compile(r"\d(?:[\d.,]*\d)?\s*(?:-|–|to)?\s*(?:\d(?:[\d.,]*\d)?\s*)?(?:µs|μs|us|usec|microsec)", re.I)
UNITS = {"us", "µs", "μs", "ms", "ns", "s", "mb", "gb", "kb", "tb", "b", "x", "mhz", "ghz", "pct", "tb/s", "gb/s", "tbps", "gbps", "w", "gflop", "tflop", "tflops", "flops"}
IDENT_RULE_WORDS = re.compile(r"(?:rule|rules|ruling|section|sec|step|gate|item|ft-?|q|§|no\.?|#|table|row)\s*$", re.I)
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SEARCH_DIRS = ("h200/results", "dev/research", "problems", "dev/kb", "h200/candidates")
SKIP_DIRS = {".git", "__pycache__", "node_modules"}
ERROR_ANSWER = [{"error": "non-H200 table"}]


# ------------------------------------------------------------------------------------------------ numbers
def to_dec(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, Decimal):
        return x if x.is_finite() else None
    if isinstance(x, (int, float)):
        try:
            d = Decimal(repr(x))
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    return None


def cell_tokens(text):
    """numeric tokens of a table cell / json string / text line (sign dropped: comparisons are on magnitudes)"""
    out = []
    for m in re.finditer(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(text)):
        try:
            out.append(Decimal(m.group(0)))
        except InvalidOperation:
            pass
    return out


def decimals(d):
    e = d.as_tuple().exponent
    return max(0, -e) if isinstance(e, int) else 0


def matches(claim, truth):
    """claim = a number somebody wrote (Decimal), truth = a number in the table (Decimal): equal, or equal after rounding truth to the claim's decimals
    (half-up or half-even, so 7.145 -> 7.14 / 7.15 both pass); signs ignored"""
    a, b = abs(claim), abs(truth)
    if a == b:
        return True
    q = Decimal(1).scaleb(-decimals(a))
    return a in (b.quantize(q, rounding=ROUND_HALF_UP), b.quantize(q, rounding=ROUND_HALF_EVEN))


def text_numbers(text, ident_ints=frozenset()):
    """numbers a reviewer wrote in a text field that rule 1 asks to be in `numbers`: -> [(token, Decimal)]"""
    s = re.sub(r"\S+\.(?:md|py|csv|json|jsonl|txt|cu|log|cuh|sh):\d+(?:[-–]\d+)?", " ", str(text))     # file:line refs
    s = re.sub(r"(?<=\w)<[^<>]*>", " ", s)                                                                # kernel<2>, kernel<(int)2>
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", s)                                                          # dates
    out = []
    for m in NUM.finditer(s):
        a, b = m.span()
        tok = m.group(0)
        pre = s[a - 1] if a else ""
        if pre.isalpha() or pre == "_":
            continue                                                                                      # fp8, E4M3, k2, sm_90 ...
        w = re.match(r"[A-Za-zµμ_][\w/]*", s[b:])
        if w and w.group(0).lower() not in UNITS:
            continue                                                                                      # 4096x8, 3d, 128threads ...
        if IDENT_RULE_WORDS.search(s[:a]):
            continue                                                                                      # rule 4, section 2, step 3, row 12
        ls = s.rfind("\n", 0, a) + 1
        if re.fullmatch(r"\s*\(?", s[ls:a]) and s[b:b + 1] in (".", ")"):
            continue                                                                                      # list marker "1)" / "2."
        if "." not in tok and "e" not in tok.lower() and int(tok) in ident_ints:
            continue
        try:
            out.append((tok, Decimal(tok)))
        except InvalidOperation:
            pass
    return out


def has_us(text):
    return bool(FALSIFIER_US.search(text or ""))


# ------------------------------------------------------------------------------------------------ files
def md5_file(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


class Miss(Exception):
    """a lookup that fails; the message is the row-invalid reason"""


class Ctx:
    """one table under review + file cache + source resolution"""

    def __init__(self, table, numeric=None, root=None, strict=False):
        self.path = Path(table).resolve()
        self.md5 = md5_file(self.path)
        self.root = Path(root).resolve() if root else REPO
        self.tabledir = self.path.parent
        self.strict = strict
        self._csv, self._json, self._text, self._index = {}, {}, {}, None
        self.headers, self.rows = self.csv(self.path)
        self.non_h200 = any(re.search(r"LOCAL|SYNTHETIC", r.get("candidate", "")) for r in self.rows)
        num = Path(numeric) if numeric else self.path.with_name(self.path.name.replace("_agent.csv", "_numeric.csv"))
        self.numeric_path = num.resolve() if num.is_file() else None
        self._num = None
        self.name = re.sub(r"_agent\.csv$", "", self.path.name)

    # ---- readers (cached)
    def csv(self, p):
        p = Path(p)
        if p not in self._csv:
            with open(p, newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh)
                rows = list(rd)
                self._csv[p] = (rd.fieldnames or [], rows)
        return self._csv[p]

    def json(self, p):
        p = Path(p)
        if p not in self._json:
            with open(p, encoding="utf-8") as fh:
                self._json[p] = json.load(fh, parse_float=Decimal, parse_int=Decimal)
        return self._json[p]

    def text(self, p):
        p = Path(p)
        if p not in self._text:
            self._text[p] = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return self._text[p]

    @property
    def numeric(self):
        if self._num is None:
            self._num = self.csv(self.numeric_path)[1] if self.numeric_path else []
        return self._num

    # ---- source resolution
    def _allowed(self, p):
        p = p.resolve()
        return any(str(p).startswith(str(r) + os.sep) or p == r for r in (self.root, self.tabledir))

    def resolve(self, src):
        s = str(src).strip().strip("`'\"")
        if not s:
            raise Miss("empty source")
        p = Path(s)
        cands = [p] if p.is_absolute() else [Path.cwd() / s, self.root / s, self.tabledir / s, self.tabledir / p.name]
        for c in cands:
            if c.is_file():
                if not self._allowed(c):
                    raise Miss(f"source {s!r} is outside the repo and the table's directory")
                return c.resolve()
        hits = self.index().get(p.name, [])
        tail = [h for h in hits if h.as_posix().endswith(p.as_posix().lstrip("./"))]
        if len(tail) == 1:
            return tail[0]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise Miss(f"source {s!r} is ambiguous ({len(hits)} files of that name, e.g. {', '.join(h.relative_to(self.root).as_posix() for h in hits[:3])}); cite the repo path")
        raise Miss(f"source file not found: {s!r}")

    def index(self):
        if self._index is None:
            self._index = {}
            for d in SEARCH_DIRS:
                for dp, dns, fns in os.walk(self.root / d):
                    dns[:] = [x for x in dns if x not in SKIP_DIRS and not x.startswith(".venv")]
                    for fn in fns:
                        self._index.setdefault(fn, []).append(Path(dp) / fn)
        return self._index

    # ---- shape labels: `<load> <layer>` (the agent csv header suffix) -> full shape texts
    def shape_matches(self, cell_shape, want):
        if not want:
            return True
        w, c = want.strip().lower(), cell_shape.strip().lower()
        if w == c:
            return True
        if _roles is not None and "layer=" in c:
            try:
                d = _roles.parse_label(cell_shape)
                if f"{d.get('load', '')} {d.get('layer', '')}".strip().lower() == w:
                    return True
            except Exception:
                pass
        return w in c


# ------------------------------------------------------------------------------------------------ lookups
def _split_clauses(loc):
    loc = re.sub(r",\s*(?=(?:column|col|field|header|row|row_id)\b)", ";", loc, flags=re.I)
    return [c.strip() for c in re.split(r"[;|\n]", loc) if c.strip()]


def parse_csv_locator(loc, headers, rows=()):
    """-> dict(col, shape, row, row_id, filters{hdr: value})"""
    out = dict(col=None, shape=None, row=None, row_id=None, filters={})
    hl = {h.lower(): h for h in headers}
    if loc.strip().lower() in hl:                                    # the whole locator is a header (agent csv: `us@decode 32 full`)
        out["col"] = hl[loc.strip().lower()]
        return out
    if "row_id" in headers:                                          # row ids contain `|`, `=` and spaces: match the known ids verbatim before splitting
        known = max((r["row_id"] for r in rows if r.get("row_id") and r["row_id"] in loc), key=len, default=None)
        if known:
            out["row_id"] = known
            loc = re.sub(r"(?i)(?:row_id\s*[=:]\s*)?" + re.escape(known), " ; ", loc, count=1)
    rest = []
    for cl in _split_clauses(loc):
        m = re.fullmatch(r"(?i)(?:csv\s+)?row(?:\s*index)?\s*[=:#]?\s*(\d+)", cl)
        if m:
            out["row"] = int(m.group(1))
            continue
        m = re.fullmatch(r"(?i)row_id\s*[=:]\s*(.+)", cl)
        if m:
            out["row_id"] = out["row_id"] or m.group(1).strip()
            continue
        m = re.fullmatch(r"([^=@]+?)\s*=\s*(.+)", cl)
        if m and m.group(1).strip().lower() in hl:
            out["filters"][hl[m.group(1).strip().lower()]] = m.group(2).strip()
            continue
        rest.append(cl)
    spec = " ".join(rest)
    spec = re.sub(r"(?i)\b(?:column|col|field|header)\b\s*[:=]?", " ", spec).strip(" :,\t")
    if spec.lower() in hl:
        out["col"] = hl[spec.lower()]
    elif "@" in spec and spec.split("@", 1)[0].strip().lower() in hl:
        left, right = spec.split("@", 1)
        out["col"], out["shape"] = hl[left.strip().lower()], right.strip()
    else:
        found = [h for h in sorted(headers, key=len, reverse=True) if re.search(r"(?<![\w@])" + re.escape(h) + r"(?![\w])", spec, re.I)]
        if found:
            out["col"] = found[0]
    if out["col"] is None:
        raise Miss(f"locator {loc!r}: no column of this csv recognised (columns: {', '.join(headers[:8])} ...)")
    return out


def _identity(arow, headers):
    """filters selecting the numeric-table rows that make up the agent row"""
    f = {k: arow[k] for k in ("problem", "candidate", "op_type", "role", "phase") if k in headers}
    if arow.get("row_kind") == "SHAPE":
        f["shape"] = arow.get("shape", "")
        if arow.get("kernel"):
            f["kernel"] = arow["kernel"]
    return f


def lookup_csv(ctx, path, loc, value, cur):
    headers, rows = ctx.csv(path)
    L = parse_csv_locator(loc, headers, rows)
    col = L["col"]
    is_agent = Path(path) == ctx.path

    def pick(rs):
        return [r for r in rs if ctx.shape_matches(r.get("shape", ""), L["shape"])] if L["shape"] and "shape" in headers else rs

    def hit(rs):
        for r in rs:
            if any(matches(value, t) for t in cell_tokens(r.get(col, ""))):
                return True
        return False

    def shown(rs):
        return ", ".join(repr(r.get(col, ""))[:40] for r in rs[:4]) or "no row"

    explicit = L["row"] is not None or L["row_id"] is not None or bool(L["filters"])
    if L["row"] is not None:
        if not 0 <= L["row"] < len(rows):
            raise Miss(f"row {L['row']} out of range (0-based data rows, {len(rows)} rows)")
        cand = [rows[L["row"]]]
    elif L["row_id"] is not None:
        cand = [r for r in rows if r.get("row_id") == L["row_id"]]
    elif L["filters"]:
        cand = [r for r in rows if all(r.get(h, "") == v or (h == "shape" and ctx.shape_matches(r.get(h, ""), v)) for h, v in L["filters"].items())]
    elif is_agent:
        cand = [rows[cur]]
    else:
        idf = _identity(ctx.rows[cur], headers)
        cand = [r for r in rows if all(r.get(h, "") == v for h, v in idf.items())] if idf else []
    cand = pick(cand)
    if cand and hit(cand):
        return "exact" if (explicit or is_agent) else "identity"
    if explicit:
        raise Miss(f"{loc!r}: no csv row selected by the clauses" if not cand else f"{loc!r}: column {col!r} holds {shown(cand)}, not {value}")
    # weak: any row of the file (after the shape filter)
    wide = pick(rows)
    if hit(wide) and not ctx.strict:
        return "weak"
    raise Miss(f"{loc!r}: column {col!r} holds {shown(cand or wide)}{' in the selected row' if cand else ''}, not {value}" + (" (anywhere in the column)" if cand else ""))


def json_leaves(obj, path):
    """-> list of leaf values at the path (greedy longest-key match, so keys may contain '.', '/', spaces)"""
    path = re.sub(r"^\s*\$\.?", "", path.strip())

    def rec(o, rest):
        rest = rest.lstrip("./")
        if rest == "":
            return [o]
        if isinstance(o, dict):
            for k in sorted(o, key=len, reverse=True):
                if rest.startswith(k) and (len(rest) == len(k) or rest[len(k)] in "./["):
                    r = rec(o[k], rest[len(k):])
                    if r:
                        return r
            m = re.match(r"\[\s*[\"']([^\"']+)[\"']\s*\]", rest)
            if m and m.group(1) in o:
                return rec(o[m.group(1)], rest[m.end():])
        elif isinstance(o, list):
            m = re.match(r"\[\s*(\d+)\s*\]|(\d+)", rest)
            if m:
                i = int(m.group(1) or m.group(2))
                if i < len(o):
                    return rec(o[i], rest[m.end():])
        return []

    return rec(obj, path)


def lookup_json(ctx, path, loc, value, cur):
    leaves = json_leaves(ctx.json(path), loc)
    if not leaves:
        raise Miss(f"json path {loc!r} not found in {Path(path).name}")
    for lf in leaves:
        if isinstance(lf, (dict, list)):
            raise Miss(f"json path {loc!r} points to a container, not a number")
        toks = [to_dec(lf)] if to_dec(lf) is not None else cell_tokens(lf) if isinstance(lf, str) else []
        if any(matches(value, t) for t in toks if t is not None):
            return "exact"
    raise Miss(f"json path {loc!r} holds {leaves[0]!r}, not {value}")


def lookup_text(ctx, path, loc, value, cur):
    lines = ctx.text(path)
    m = re.search(r"(?i)\blines?\s*[=:#]?\s*(\d+)(?:\s*[-–]\s*(\d+))?|\bL(\d+)(?:\s*[-–]\s*L?(\d+))?|^\s*:?(\d+)\s*$", loc)
    if m:
        a = int(m.group(1) or m.group(3) or m.group(5))
        b = int(m.group(2) or m.group(4) or a)
        if not 1 <= a <= len(lines):
            raise Miss(f"line {a} out of range ({len(lines)} lines)")
        seg = lines[a - 1:b]
        if any(matches(value, t) for ln in seg for t in cell_tokens(ln)):
            return "exact"
        raise Miss(f"line {a}-{b} of {Path(path).name} does not contain {value}")
    if not ctx.strict and any(matches(value, t) for ln in lines for t in cell_tokens(ln)):
        return "weak"
    raise Miss(f"locator {loc!r} names no line of {Path(path).name} and the value {value} is not in the file" if not ctx.strict else f"locator {loc!r} names no line (strict)")


def lookup(ctx, entry, cur):
    path = ctx.resolve(entry["source"])
    ext = path.suffix.lower()
    value = to_dec(entry["value"])
    if ext == ".csv":
        return lookup_csv(ctx, path, entry["locator"], value, cur)
    if ext == ".json":
        return lookup_json(ctx, path, entry["locator"], value, cur)
    return lookup_text(ctx, path, entry["locator"], value, cur)


# ------------------------------------------------------------------------------------------------ row facts from the table
def row_facts(ctx, i):
    arow = ctx.rows[i]
    kinds = [k.strip() for k in arow.get("floor_kinds", "").split(",") if k.strip()]
    share_only = any(SHARE_ONLY.search(str(v)) for v in arow.values())
    moved = bool(arow.get("time_moved_shapes") or arow.get("moved_to_from"))
    f = dict(floor_kinds=kinds, floor_none=any(k.lower().startswith("none") for k in kinds), share_only=share_only, moved=moved)
    f["ratio_nom_median"] = _dec_or_none(arow.get("ratio_nom_median"))
    idf = _identity(arow, ctx.numeric[0].keys() if ctx.numeric else [])
    mem = [r for r in ctx.numeric if all(r.get(h, "") == v for h, v in idf.items())] if ctx.numeric and idf else []
    f["numeric_rows"] = len(mem)
    ach = [d for d in (_dec_or_none(r.get("excess_ratio_achievable")) for r in mem) if d is not None]
    f["ratio_ach"] = Decimal(str(statistics.median([float(d) for d in ach]))) if ach else None
    f["placeholder"] = any("placeholder" in (r.get("achievable_basis", "") or "").lower() for r in mem)
    return f


def _dec_or_none(v):
    try:
        d = Decimal(str(v).strip())
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ validation
class RowResult:
    def __init__(self, i):
        self.i, self.reasons, self.warnings, self.answer = i, [], [], None

    @property
    def valid(self):
        return not self.reasons

    def bad(self, msg):
        self.reasons.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)


def _isstr(x):
    return isinstance(x, str)


def read_answers(path):
    """-> (answers list | None, file-level reasons, notes)"""
    reasons, notes = [], []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        return None, [f"cannot read {path}: {e}"], notes
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", t, re.S)
    if m:
        t = m.group(1)
        notes.append("answer was wrapped in a code fence (tolerated)")
    try:
        data = json.loads(t, parse_float=Decimal, parse_int=Decimal, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (ValueError, RecursionError) as e:
        return None, [f"not a JSON document (the prompt allows no prose outside the list): {str(e)[:120]}"], notes
    if not isinstance(data, list):
        return None, ["top level is not a JSON list"], notes
    return data, reasons, notes


def validate_row(ctx, i, a, ident_ints):
    R = RowResult(i)
    R.answer = a
    arow = ctx.rows[i]
    if not isinstance(a, dict):
        R.bad("element is not a JSON object")
        return R
    if "error" in a:
        R.bad(f"error element inside a row list: {a.get('error')!r}")
        return R
    missing = [k for k in KEYS if k not in a]
    if missing:
        R.bad(f"missing keys: {', '.join(missing)}")
        return R
    extra = [k for k in a if k not in KEYS]
    if extra:
        R.warn(f"extra keys ignored: {', '.join(extra)}")
    # ---- identity
    if a["table_md5"] != ctx.md5:
        R.bad(f"table_md5 {a['table_md5']!r} != md5 of the table file {ctx.md5}")
    if to_dec(a["row"]) is None or to_dec(a["row"]) != i:
        R.bad(f"row index {a['row']!r}, expected {i} (answers must be in table order)")
    rk = a["row_key"]
    if not isinstance(rk, dict):
        R.bad("row_key is not an object")
    else:
        diff = [f"{k}: {rk.get(k)!r} != {arow.get(k, '')!r}" for k in ROW_KEY_FIELDS if str(rk.get(k) if rk.get(k) is not None else "") != arow.get(k, "")]
        if diff:
            R.bad("row_key does not match the csv row (" + "; ".join(diff) + ")")
    # ---- types and enums
    for k in ("mechanism", "why_lost", "falsifier", "needed_reason", "how_to_cut", "est_basis", "time_moves_to", "rule_risk"):
        if not _isstr(a[k]):
            R.bad(f"{k} is not a string")
    for k, allowed in (("why_kind", WHY_KINDS), ("needed", NEEDED), ("cut_kind", CUT_KINDS), ("confidence", CONFIDENCE)):
        if a[k] not in allowed:
            R.bad(f"{k} {a[k]!r} not in {{{', '.join(allowed)}}}")
    if a["est_status"] not in EST_STATUS:
        R.bad(f"est_status {a['est_status']!r} not in {{claimed, measured, null}}")
    est = a["est_us"]
    if est is not None and to_dec(est) is None:
        R.bad(f"est_us {est!r} is not a number or JSON null" + (" (the string \"null\" is not null)" if _isstr(est) else ""))
        est = "bad"
    if _isstr(a["rule_risk"]) and not (a["rule_risk"] == "none" or re.match(r"rule-break:\s*\S", a["rule_risk"])):
        R.bad(f"rule_risk {a['rule_risk']!r} is neither `none` nor `rule-break: <which>`")
    elif _isstr(a["rule_risk"]) and a["rule_risk"].startswith("rule-break") and not cell_tokens(a["rule_risk"]):
        R.warn("rule_risk names a rule-break without its size (no number)")
    if _isstr(a["why_lost"]) and not a["why_lost"].strip():
        R.bad("why_lost is empty")
    # ---- evidence / numbers structure
    ev = a["evidence"]
    ev_ok = []
    if not isinstance(ev, list):
        R.bad("evidence is not a list")
        ev = []
    for j, e in enumerate(ev):
        if not (isinstance(e, dict) and _isstr(e.get("source")) and e.get("source", "").strip() and e.get("method") in METHODS):
            R.bad(f"evidence[{j}] needs a non-empty string source and a method in {{{', '.join(METHODS)}}}")
        else:
            ev_ok.append(e)
    causal = []
    for e in ev_ok:
        if e["method"] in CAUSAL:
            if NCU_SOURCE.search(e["source"]):
                R.bad(f"evidence method {e['method']!r} cites an ncu-share file ({e['source']}): a share file is a mechanism, never a cause")
            else:
                causal.append(e)
    nums = a["numbers"]
    nums_ok = []
    if not isinstance(nums, list):
        R.bad("numbers is not a list")
        nums = []
    for j, n in enumerate(nums):
        if not (isinstance(n, dict) and to_dec(n.get("value")) is not None and _isstr(n.get("unit")) and _isstr(n.get("source")) and n.get("source", "").strip()
                and _isstr(n.get("locator")) and n.get("locator", "").strip()):
            R.bad(f"numbers[{j}] needs a numeric value, a unit and a non-empty source + locator")
        else:
            nums_ok.append(n)
    if R.reasons and any(r.startswith(("missing", "element")) for r in R.reasons):
        return R
    facts = row_facts(ctx, i)
    wk, st = a["why_kind"], a["est_status"]
    # ---- R0
    if est is not None and est != "bad" and st is None:
        R.bad("est_us is set but est_status is null (an estimate is `claimed` or `measured`)")
    if est is None and st is not None:
        R.warn(f"est_status {st!r} with est_us null")
    if st == "measured" and not causal:
        R.bad("est_status `measured` needs a causal arm (stamps / causal / ablation / bytes_only / compute_only / barrier_removed / kernel_removed) in evidence (rule 0)")
    # ---- R2
    if wk == "measured" and not causal:
        R.bad("why_kind `measured` has no causal evidence (stamps / causal / ablation / bytes_only / compute_only / barrier_removed / kernel_removed); ncu_share / nsys / other alone is a mechanism, not a cause (rule 2)")
    # ---- R3
    if wk == "untested_hypothesis" and _isstr(a["falsifier"]):
        f = a["falsifier"]
        if not f.strip():
            R.bad("why_kind `untested_hypothesis` needs a falsifier (rule 3)")
        else:
            if not FALSIFIER_ARM.search(f):
                R.bad("falsifier names no causal arm (ablation / bytes-only / compute-only / barrier removed / kernel removed / stamps); an ncu stall drop is not a falsifier (rule 3)")
            if not has_us(f):
                R.bad("falsifier gives no expected time in us (rule 3)")
    elif wk != "untested_hypothesis" and _isstr(a["falsifier"]) and a["falsifier"].strip():
        R.warn(f"falsifier is set for why_kind {wk} (the prompt: empty if measured / at_floor)")
    # ---- R4
    if facts["share_only"]:
        if est is not None:
            R.bad("share-only row (gain `n/a (share only)` / pass `ncu-proportion x clean time`): est_us must be null (rule 4)")
        if a["needed"] == "cuttable" and not causal:
            R.bad("share-only row: `cuttable` on a share basis alone (no causal arm in evidence) (rule 4)")
    # ---- R5
    if wk == "at_floor":
        if facts["floor_none"]:
            R.bad(f"at_floor is forbidden: floor_kinds = {','.join(facts['floor_kinds'])} (ceiling only, no latency floor) (rule 5)")
        ra = facts["ratio_ach"]
        if ctx.numeric_path is None:
            R.bad("at_floor cannot be checked: the numeric table (<problem>_numeric.csv) was not found next to the agent csv")
        elif ra is None:
            R.bad("at_floor: the row has no achievable ratio in the numeric table (no floor to be at) (rule 5)")
        elif ra > Decimal("1.05"):
            R.bad(f"at_floor needs the achievable ratio <= 1.05; the row's is {ra:.4g} (median excess_ratio_achievable of {facts['numeric_rows']} numeric rows) (rule 5)")
        if facts["placeholder"]:
            rn = facts["ratio_nom_median"]
            if rn is None or rn > Decimal("1.05"):
                R.bad(f"achievable_basis is PLACEHOLDER: at_floor also needs ratio_nom <= 1.05; ratio_nom_median is {rn} (rule 5)")
    # ---- R6
    tm = a["time_moves_to"] if _isstr(a["time_moves_to"]) else ""
    if facts["moved"]:
        if not tm.strip():
            R.bad("time_moved_shapes / moved_to_from is set: time_moves_to must address it (rule 6)")
        elif re.fullmatch(r"(?i)\s*nowhere\W*", tm):
            R.bad("time_moves_to `nowhere` needs one sentence why (rule 6)")
    # ---- R1: numbers
    texts = {k: a[k] for k in R1_FIELDS if _isstr(a[k])}
    values = [to_dec(n["value"]) for n in nums_ok]
    for k, t in texts.items():
        for tok, d in text_numbers(t, ident_ints):
            if not any(matches(d, v) for v in values):
                R.bad(f"{k}: the number {tok} is not in `numbers` (rule 1)")
    for j, n in enumerate(nums_ok):
        try:
            q = lookup(ctx, n, i)
            if q == "weak":
                R.warn(f"numbers[{j}] {n['value']} found only by a weak locator match ({n['source']} / {n['locator']})")
        except Miss as e:
            R.bad(f"numbers[{j}] {n['value']} {n['unit']}: {e}")
        except (OSError, ValueError, KeyError, IndexError) as e:
            R.bad(f"numbers[{j}] {n['value']}: lookup failed ({type(e).__name__}: {e})")
    # a causal evidence source must exist (a cited arm file that is not there proves nothing)
    for e in causal:
        try:
            ctx.resolve(e["source"])
        except Miss as m:
            R.bad(f"causal evidence ({e['method']}): {m}")
    return R


def ident_ints_of(arow, headers):
    toks = " ".join([arow.get(k, "") for k in ("shape", "role", "phase", "candidate")] + [h.split("@", 1)[1] for h in headers if "@" in h])
    return frozenset(int(t) for t in re.findall(r"(?<![\w.])\d+(?![\w.])", toks))


class FileResult:
    def __init__(self, label, path):
        self.label, self.path, self.reasons, self.notes, self.rows, self.stop = label, str(path), [], [], [], False

    @property
    def n_valid(self):
        return sum(1 for r in self.rows if r.valid)

    @property
    def file_ok(self):
        return not self.reasons


def validate_file(ctx, path, label=None):
    F = FileResult(label or Path(path).stem, path)
    data, reasons, notes = read_answers(path)
    F.notes += notes
    if data is None:
        F.reasons += reasons
        F.rows = [_all_bad(i, "; ".join(reasons)) for i in range(len(ctx.rows))]
        return F
    is_err = len(data) == 1 and isinstance(data[0], dict) and set(data[0]) == {"error"}
    if ctx.non_h200:
        if data == ERROR_ANSWER or (is_err and data[0]["error"] == "non-H200 table"):
            F.stop = True
            F.notes.append("non-H200 table: stop rule answered correctly")
        else:
            F.reasons.append("the candidate column contains LOCAL / SYNTHETIC: the only valid answer is [{\"error\": \"non-H200 table\"}]")
            F.rows = [_all_bad(i, F.reasons[-1]) for i in range(len(ctx.rows))]
        return F
    if is_err:
        F.reasons.append(f"answered {data[0]['error']!r} for a table whose candidate is a real H200 run (stop rule misused)")
        F.rows = [_all_bad(i, F.reasons[-1]) for i in range(len(ctx.rows))]
        return F
    if len(data) != len(ctx.rows):
        F.reasons.append(f"{len(data)} elements for {len(ctx.rows)} table rows (every row must be answered, in order)")
    for i in range(len(ctx.rows)):
        if i >= len(data):
            F.rows.append(_all_bad(i, "row missing from the answer"))
        else:
            F.rows.append(validate_row(ctx, i, data[i], ident_ints_of(ctx.rows[i], ctx.headers)))
    return F


def _all_bad(i, msg):
    r = RowResult(i)
    r.bad(msg)
    return r


def key_of(row):
    return {k: row.get(k, "") for k in ROW_KEY_FIELDS}


# ------------------------------------------------------------------------------------------------ report
def report_validate(ctx, F, as_json=False):
    if as_json:
        return json.dumps(dict(table=ctx.path.name, table_md5=ctx.md5, file=F.path, file_reasons=F.reasons, notes=F.notes, stop_rule_ok=F.stop,
                               n_rows=len(ctx.rows), n_valid=F.n_valid,
                               rows=[dict(row=r.i, key=key_of(ctx.rows[r.i]), status="VALID" if r.valid else "INVALID", reasons=r.reasons, warnings=r.warnings) for r in F.rows]), indent=1)
    L = [f"validate {F.path} against {ctx.path.name} (md5 {ctx.md5}, prompt {PROMPT_MD5}{', strict' if ctx.strict else ''})"]
    L += [f"FILE: {x}" for x in F.reasons] + [f"note: {x}" for x in F.notes]
    for r in F.rows:
        k = ctx.rows[r.i]
        head = f"row {r.i:>3} {r.valid and 'VALID  ' or 'INVALID'} {k['row_kind']} {k['op_type']}/{k['role']}/{k['phase'] or '-'} [{k['shape'][:40]}]"
        L.append(head)
        L += [f"          - {x}" for x in r.reasons] + [f"          ~ warning: {x}" for x in r.warnings]
    if F.stop:
        L.append("non-H200 table: nothing to validate row by row")
    else:
        L.append(f"{F.n_valid} of {len(ctx.rows)} rows VALID" + ("" if F.file_ok else "; FILE INVALID"))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ merge
def merge(ctx, files, min_valid=2):
    rows = []
    for i, arow in enumerate(ctx.rows):
        valid = [(F.label, F.rows[i]) for F in files if i < len(F.rows) and F.rows[i].valid and not F.stop]
        invalid = [(F.label, F.rows[i].reasons) for F in files if i < len(F.rows) and not F.rows[i].valid]
        item = dict(row=i, key=key_of(arow), n_reviewers=len(files), n_valid=len(valid), invalid=[dict(reviewer=l, reasons=r) for l, r in invalid])
        ans = [(l, r.answer) for l, r in valid]
        item["reviewers"] = [dict(reviewer=l, why_kind=a["why_kind"], needed=a["needed"], cut_kind=a["cut_kind"], confidence=a["confidence"], why_lost=a["why_lost"],
                                  mechanism=a["mechanism"], falsifier=a["falsifier"], est_us=_jv(a["est_us"]), est_status=a["est_status"], rule_risk=a["rule_risk"],
                                  time_moves_to=a["time_moves_to"]) for l, a in ans]
        if not ans:
            item.update(status="NO_VALID", reason="no valid answer for this row")
        elif len(ans) == 1:
            item.update(status="UNCONFIRMED", reason=f"only one valid answer ({ans[0][0]}); nothing to agree with")
        else:
            diff = [f for f in ("why_kind", "needed", "cut_kind") if len({a[f] for _, a in ans}) > 1]
            low = [l for l, a in ans if a["confidence"] == "low"]
            if not diff and not low and len(ans) >= min_valid:
                item.update(status="CONFIRMED", reason="all valid reviewers agree on why_kind, needed, cut_kind; none is low",
                            agreed=dict(why_kind=ans[0][1]["why_kind"], needed=ans[0][1]["needed"], cut_kind=ans[0][1]["cut_kind"]))
            else:
                why = [f"{f} differs ({', '.join(f'{l}={a[f]}' for l, a in ans)})" for f in diff]
                if low:
                    why.append("confidence low: " + ", ".join(low))
                if len(ans) < min_valid:
                    why.append(f"fewer than {min_valid} valid answers")
                item.update(status="DISAGREE", reason="; ".join(why))
        rows.append(item)
    return rows


def _jv(x):
    d = to_dec(x)
    return None if d is None else float(d)


def write_merged(ctx, files, rows, out_dir, min_valid):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    meta = dict(table=ctx.path.name, table_md5=ctx.md5, prompt_md5=PROMPT_MD5, min_valid=min_valid, strict=ctx.strict, non_h200=ctx.non_h200,
                rule="CONFIRMED = >= min_valid valid answers, all agree on why_kind + needed + cut_kind, none low; otherwise DISAGREE; NEVER a majority vote",
                reviewers=[dict(label=F.label, file=F.path, md5=md5_file(F.path) if Path(F.path).is_file() else None, file_reasons=F.reasons, notes=F.notes,
                                n_valid=F.n_valid, n_rows=len(ctx.rows)) for F in files],
                counts=counts)
    jp, mp = out_dir / f"merged_{ctx.name}.json", out_dir / f"merged_{ctx.name}.md"
    jp.write_text(json.dumps(dict(meta, rows=rows), indent=1, default=str))
    L = [f"# Merged reviewer answers: {ctx.name}", "",
         f"Table `{ctx.path.name}` md5 `{ctx.md5}`; prompt md5 `{PROMPT_MD5}`; written by `agent_kit/merge.py merge`. **No majority vote**: a row is CONFIRMED only when at least {min_valid} VALID "
         "answers exist, all of them agree on `why_kind`, `needed` and `cut_kind`, and none has confidence `low`; everything else with >= 2 valid answers is DISAGREE (it gets a causal test, not a vote). "
         "Invalid rows do not count. Agreement is on the three labels only; a confirmed label is not a confirmed number (`est_us` is shown per reviewer, never merged).", "",
         "## Reviewers", "", "| reviewer | file | valid rows | file-level problems |", "|---|---|---|---|"]
    for F in files:
        L.append(f"| {F.label} | {F.path} | {F.n_valid} of {len(ctx.rows)} | {'; '.join(F.reasons + F.notes) or '-'} |")
    L += ["", "## Summary", "", "| status | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(counts.items())]
    L += ["", "## All rows", "", "| row | kind | op/role/phase | shape | status | reason |", "|---|---|---|---|---|---|"]
    for r in rows:
        k = r["key"]
        L.append(f"| {r['row']} | {k['row_kind']} | {k['op_type']}/{k['role']}/{k['phase'] or '-'} | {k['shape'][:48]} | {r['status']} | {r['reason']} |")
    L += ["", "## DISAGREE (each valid reviewer's own words)", ""]
    for r in rows:
        if r["status"] != "DISAGREE":
            continue
        k = r["key"]
        L += [f"### row {r['row']}: {k['row_kind']} {k['op_type']}/{k['role']}/{k['phase'] or '-'} [{k['shape']}]", "", f"{r['reason']}", ""]
        for v in r["reviewers"]:
            L += [f"- **{v['reviewer']}**: why_kind `{v['why_kind']}`, needed `{v['needed']}`, cut_kind `{v['cut_kind']}`, confidence `{v['confidence']}`, est_us {v['est_us']} ({v['est_status']}), rule_risk {v['rule_risk']}",
                  f"  - why_lost: {v['why_lost']}", f"  - mechanism: {v['mechanism']}", f"  - falsifier: {v['falsifier'] or '(none)'}"]
        L += [f"- invalid, not counted: {x['reviewer']}" for x in r["invalid"]] + [""]
    L += ["## UNCONFIRMED / NO_VALID", ""]
    for r in rows:
        if r["status"] in ("UNCONFIRMED", "NO_VALID"):
            k = r["key"]
            L.append(f"- row {r['row']} {k['op_type']}/{k['role']}/{k['phase'] or '-'} [{k['shape'][:40]}]: {r['reason']}" +
                     "".join(f"; {x['reviewer']} invalid: {x['reasons'][0][:100]}" for x in r["invalid"]))
    L += ["", "## Invalid rows by reviewer (first reason)", ""]
    for F in files:
        bad = [x for x in F.rows if not x.valid]
        L.append(f"- **{F.label}**: {len(bad)} invalid" + ("" if not bad else ": " + "; ".join(f"row {x.i}: {x.reasons[0][:90]}" for x in bad[:25]) + (" ..." if len(bad) > 25 else "")))
    mp.write_text("\n".join(L) + "\n")
    return mp, jp


# ------------------------------------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("answers")
    m = sub.add_parser("merge")
    m.add_argument("answers", nargs="+", help="[label=]path.json, one per reviewer")
    m.add_argument("--out")
    m.add_argument("--min-valid", type=int, default=2)
    for p in (v, m):
        p.add_argument("--table", required=True, help="the <problem>_agent.csv the reviewers were given (its md5 is the table_md5)")
        p.add_argument("--numeric", help="<problem>_numeric.csv (default: next to the agent csv)")
        p.add_argument("--root", help="repo root for source lookup (default: this repo)")
        p.add_argument("--strict", action="store_true", help="weak locator matches (any row / whole file) count as misses")
    v.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ctx = Ctx(args.table, args.numeric, args.root, args.strict)
    if args.cmd == "validate":
        F = validate_file(ctx, args.answers)
        print(report_validate(ctx, F, args.json))
        return 0 if F.file_ok and F.n_valid == len(ctx.rows) or F.stop else 1
    files = []
    for a in args.answers:
        label, _, path = a.partition("=") if "=" in a and not Path(a).exists() else (None, None, a)
        files.append(validate_file(ctx, path, label or None))
    rows = merge(ctx, files, args.min_valid)
    mp, jp = write_merged(ctx, files, rows, args.out or Path(files[0].path).resolve().parent, args.min_valid)
    cnt = {}
    for r in rows:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    print(f"{mp}\n{jp}\n" + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    for F in files:
        print(f"  {F.label}: {F.n_valid} of {len(ctx.rows)} rows valid" + ("" if F.file_ok else f"; FILE: {F.reasons[0]}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
