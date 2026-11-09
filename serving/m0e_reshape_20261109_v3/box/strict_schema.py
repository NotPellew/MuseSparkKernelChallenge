"""Strict record schemas for the M0e v7 scorers (box/stage2b_score.py, box/m0e_score.py). Standard library only, Python 3.6+.

v7 (Yannic, 2026-11-08, AskUserQuestion, decision B): every record the verdict reads is checked ONCE at load against a strict
schema taken from its PRODUCER (box/stage2b_arm.py, box/make_overlay_m0e.py, box/stage2b_handoff.py, box/m0e_probe.py,
box/run_m0e.sh and the pinned rp_lib.sh / hfrange.py) and from the rule text, never from the scorer:
  - duplicate JSON keys reject the whole record (object_pairs_hook), as does any byte that is not UTF-8 JSON;
  - required keys, and no key the producer does not write;
  - exact types: a bool is never an int or a float, an int never a float, a float never an int;
  - value domains where the producer can only write that: finite, nonnegative, 32-hex md5 strings, nonempty inventories,
    list element types, absolute paths.
Anything else is a violation with the category the rule text gives it (default INCOMPLETE in stage 3, a finding = STAGE 2
FAIL in stage 2b). The decision code reads only what validated: a scorer replaces every rejected UNIT (a subtree marked
unit=True, or the whole record) by REJ and its decisions skip REJ, so a malformed value never reaches a comparison.

NaN and Infinity tokens parse (m0e_probe.py writes json.dumps with its default allow_nan); each field says whether it
admits them.
"""
import json
import math
import re

INCOMPLETE, INVALID, FAIL = "INCOMPLETE", "INVALID", "FAIL"
MD5_RE = re.compile(r"[0-9a-f]{32}")          # matched with fullmatch: no trailing newline slips through
SHA256_RE = re.compile(r"[0-9a-f]{64}")
UTC_RE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


class _Rej:
    """The value a scorer sees in place of a rejected unit. It is not JSON, so no decision can mistake it for data."""

    def __repr__(self):
        return "REJECTED"

    def __bool__(self):
        raise TypeError("a rejected unit was read by decision code")


REJ = _Rej()


class DuplicateKey(ValueError):
    pass


def _pairs(kv):
    d = {}
    for k, v in kv:
        if k in d:
            raise DuplicateKey("duplicate JSON key %r" % k)
        d[k] = v
    return d


def parse_json(data):
    """bytes -> value; ValueError on non-UTF-8, invalid JSON or a duplicate key at any depth."""
    return json.loads(data.decode("utf-8"), object_pairs_hook=_pairs)


def load_json(path):
    """('missing', None, why) | ('unreadable', None, why) | ('ok', value, '')."""
    try:
        with open(str(path), "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        return "missing", None, "no such file"
    except OSError as exc:
        return "unreadable", None, "%s: %s" % (type(exc).__name__, exc)
    try:
        return "ok", parse_json(data), ""
    except (ValueError, RecursionError) as exc:
        return "unreadable", None, "%s: %s" % (type(exc).__name__, str(exc)[:120])


def _r(v):
    s = repr(v)
    return s if len(s) <= 90 else s[:87] + "..."


class Node:
    """A schema node. cat: the category of a violation here (inherited by children unless they set their own);
    name: how a message names the field; unit: a scorer may reject just this subtree."""
    desc = "a value"

    def __init__(self, cat=None, name=None, unit=False, missing_name=None):
        self.cat, self.name, self.unit, self.missing_name = cat, name, unit, missing_name

    def validate(self, v, path="", cat=INCOMPLETE, units=None, out=None):
        """Append (category, path, message, unit_path) for every violation; unit_path is the innermost enclosing unit."""
        out = [] if out is None else out
        cat = self.cat or cat
        if self.unit:
            units = path
        self._check(v, path, cat, units, out)
        return out

    def bad(self, out, cat, path, units, msg):
        out.append((cat, path, msg, units))

    def label(self, path):
        if self.name:
            return self.name
        m = re.search(r"(?:^|\.)([^.\[\]]+)$", path)
        return m.group(1) if m else ("entry" if path else "record")

    def wrong(self, out, cat, path, units, v, desc=None):
        self.bad(out, cat, path, units, "%s %s is not %s" % (self.label(path), _r(v), desc or self.desc))

    def _check(self, v, path, cat, units, out):
        raise NotImplementedError


class Any(Node):
    desc = "any JSON value"

    def _check(self, v, path, cat, units, out):
        pass


class Null(Node):
    desc = "null"

    def _check(self, v, path, cat, units, out):
        if v is not None:
            self.wrong(out, cat, path, units, v)


class Bool(Node):
    desc = "a bool"

    def __init__(self, const=None, **kw):
        super().__init__(**kw)
        self.const = const
        if const is not None:
            self.desc = "exactly %s" % ("true" if const else "false")

    def _check(self, v, path, cat, units, out):
        if type(v) is not bool or (self.const is not None and v is not self.const):
            self.wrong(out, cat, path, units, v)


class Int(Node):
    def __init__(self, lo=None, hi=None, **kw):
        super().__init__(**kw)
        self.lo, self.hi = lo, hi
        self.desc = "an int" + ("" if lo is None else " >= %s" % lo) + ("" if hi is None else " <= %s" % hi)

    def _check(self, v, path, cat, units, out):
        if type(v) is not int or (self.lo is not None and v < self.lo) or (self.hi is not None and v > self.hi):
            self.wrong(out, cat, path, units, v)


class Float(Node):
    """A JSON float (Python's json writes every float with a point or an exponent, or as NaN / Infinity)."""

    def __init__(self, lo=None, hi=None, finite=True, gt=None, **kw):
        super().__init__(**kw)
        self.lo, self.hi, self.finite, self.gt = lo, hi, finite, gt
        self.desc = ("a finite float" if finite else "a float") + ("" if lo is None else " >= %s" % lo) + \
            ("" if gt is None else " > %s" % gt) + ("" if hi is None else " <= %s" % hi)

    def _check(self, v, path, cat, units, out):
        ok = type(v) is float and (not self.finite or math.isfinite(v))
        if ok and not math.isnan(v):   # a NaN, where admitted (finite=False), is left to the decision's own nonfinite rule
            ok = (self.lo is None or v >= self.lo) and (self.gt is None or v > self.gt) and (self.hi is None or v <= self.hi)
        if not ok:
            self.wrong(out, cat, path, units, v)


class Str(Node):
    def __init__(self, pattern=None, choices=None, nonempty=False, absolute=False, desc=None, **kw):
        super().__init__(**kw)
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern
        self.choices, self.nonempty, self.absolute = choices, nonempty, absolute
        self.desc = desc or ("one of %s" % sorted(choices) if choices else "an absolute path" if absolute else
                             "a nonempty str" if nonempty else "a str")

    def _check(self, v, path, cat, units, out):
        ok = type(v) is str
        ok = ok and (self.choices is None or v in self.choices) and (not self.nonempty or v != "")
        ok = ok and (not self.absolute or (v.startswith("/") and "\0" not in v))
        ok = ok and (self.pattern is None or self.pattern.fullmatch(v) is not None)
        if not ok:
            self.wrong(out, cat, path, units, v)


def Md5(**kw):
    return Str(pattern=MD5_RE, desc="a 32-hex md5", **kw)


def Utc(**kw):
    return Str(pattern=UTC_RE, desc="a UTC time YYYY-MM-DDTHH:MM:SSZ", **kw)


class Const(Node):
    """Exactly this JSON value, types included (True is not 1, 1 is not 1.0)."""

    def __init__(self, value, **kw):
        super().__init__(**kw)
        self.value = value
        self.desc = "exactly %s" % _r(value)

    def _check(self, v, path, cat, units, out):
        if not same(v, self.value):
            self.wrong(out, cat, path, units, v)


class OneOf(Node):
    """Valid if any alternative is; otherwise one violation naming all of them."""

    def __init__(self, *alts, **kw):
        super().__init__(**kw)
        self.alts = alts
        self.desc = " or ".join(a.desc for a in alts)

    def _check(self, v, path, cat, units, out):
        for a in self.alts:
            if not a.validate(v, path, cat, units, []):
                return
        self.wrong(out, cat, path, units, v)


class List(Node):
    def __init__(self, elem, n=None, min_n=None, max_n=None, unique=False, **kw):
        super().__init__(**kw)
        self.elem, self.n, self.min_n, self.max_n, self.unique = elem, n, min_n, max_n, unique
        self.desc = "a list" + ("" if n is None else " of exactly %d" % n) + ("" if min_n is None else " of at least %d" % min_n)

    def _check(self, v, path, cat, units, out):
        if type(v) is not list:
            self.wrong(out, cat, path, units, v)
            return
        if (self.n is not None and len(v) != self.n) or (self.min_n is not None and len(v) < self.min_n) or \
                (self.max_n is not None and len(v) > self.max_n):
            self.bad(out, cat, path, units, "%s has %d entries, want %s" % (
                self.label(path), len(v), self.n if self.n is not None else ">= %s" % self.min_n if self.min_n is not None
                else "<= %s" % self.max_n))
        for i, x in enumerate(v):
            self.elem.validate(x, "%s[%d]" % (path, i), cat, units, out)
        if self.unique:
            seen = [json.dumps(x, sort_keys=True) for x in v]
            if len(set(seen)) != len(seen):
                self.bad(out, cat, path, units, "%s has duplicate entries" % self.label(path))


class Obj(Node):
    """A JSON object with exactly these keys: req (required), opt (optional). missing={key: category} overrides the
    category of a missing required key (default: the child's own category, else this node's)."""
    desc = "an object"

    def __init__(self, req=None, opt=None, missing=None, **kw):
        super().__init__(**kw)
        self.req, self.opt, self.missing = dict(req or {}), dict(opt or {}), dict(missing or {})

    def _check(self, v, path, cat, units, out):
        if type(v) is not dict:
            self.wrong(out, cat, path, units, v)
            return
        for k, node in self.req.items():
            sub = "%s.%s" % (path, k) if path else k
            if k not in v:
                c = self.missing.get(k) or node.cat or cat
                self.bad(out, c, sub, sub if node.unit else units, "no %s field (incomplete record)" % (node.missing_name or k))
            else:
                node.validate(v[k], sub, cat, units, out)
        for k, node in self.opt.items():
            if k in v:
                node.validate(v[k], "%s.%s" % (path, k) if path else k, cat, units, out)
        for k in v:
            if k not in self.req and k not in self.opt:
                self.bad(out, cat, "%s.%s" % (path, k) if path else str(k), units,
                         "unexpected field %s (the producer does not write it)" % _r(k))


class Map(Node):
    """A JSON object with free keys: every key matches `key`, every value `val`; at least min_n entries."""

    def __init__(self, key, val, min_n=0, **kw):
        super().__init__(**kw)
        self.key, self.val, self.min_n = key, val, min_n
        self.desc = "a {%s: %s} object" % (key.desc, val.desc) + (" with at least %d entries" % min_n if min_n else "")

    def _check(self, v, path, cat, units, out):
        if type(v) is not dict or len(v) < self.min_n:
            self.wrong(out, cat, path, units, v)
            return
        for k, x in v.items():
            sub = "%s[%s]" % (path, _r(k))
            self.key.validate(k, sub, cat, units, out)
            self.val.validate(x, sub, cat, units, out)


class Tuple(Node):
    """A JSON list of exactly len(nodes) entries, entry i matching nodes[i]."""

    def __init__(self, *nodes, **kw):
        super().__init__(**kw)
        self.nodes = nodes
        self.desc = "a list [%s]" % ", ".join(n.desc for n in nodes)

    def _check(self, v, path, cat, units, out):
        if type(v) is not list or len(v) != len(self.nodes):
            self.wrong(out, cat, path, units, v)
            return
        for i, (x, node) in enumerate(zip(v, self.nodes)):
            node.validate(x, "%s[%d]" % (path, i), cat, units, out)


class Check(Node):
    """A schema node plus a predicate over the (already type-valid) value: fn(v) -> None, a message (this node's
    category), or a list of (category, message) for checks whose rule text gives them different categories."""

    def __init__(self, node, fn, **kw):
        super().__init__(**kw)
        self.node, self.fn = node, fn
        self.desc = node.desc

    def _check(self, v, path, cat, units, out):
        n = len(out)
        self.node.validate(v, path, cat, units, out)
        found = self.fn(v, out[n:]) if getattr(self.fn, "sees_violations", False) else (self.fn(v) if len(out) == n else None)
        for c, msg in ([(cat, found)] if isinstance(found, str) else found or []):
            self.bad(out, c, path, units, "%s: %s" % (self.label(path), msg))


class Switch(Node):
    """Choose the schema by the value itself: pick(v) -> a node (called only on a dict)."""

    def __init__(self, pick, **kw):
        super().__init__(**kw)
        self.pick = pick
        self.desc = "an object"

    def _check(self, v, path, cat, units, out):
        if type(v) is not dict:
            self.wrong(out, cat, path, units, v)
            return
        self.pick(v).validate(v, path, cat, units, out)


def same(a, b):
    """Strict JSON equality: equal values of equal JSON types (bool, int and float never compare across)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def apply_units(rec, violations):
    """The record the decision code may read: every unit with a violation replaced by REJ (a missing required unit too).
    A violation outside every unit rejects the whole record (returns REJ)."""
    if any(u is None or u == "" for _, _, _, u in violations):
        return REJ
    for u in sorted({u for _, _, _, u in violations}, key=len):
        parent, key = _walk(rec, u)
        if parent is not None:
            parent[key] = REJ
    return rec


def _walk(rec, path):
    """(container, key) of a dotted path with [i] list indices, as Node.validate writes them; (None, None) if not there."""
    cur, parts = rec, re.findall(r"[^.\[\]]+|\[\d+\]", path)
    for i, p in enumerate(parts):
        key = int(p[1:-1]) if p.startswith("[") else p
        if i == len(parts) - 1:
            if isinstance(cur, dict) or (isinstance(cur, list) and isinstance(key, int) and key < len(cur)):
                return cur, key
            return None, None
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError):
            return None, None
        if cur is REJ:
            return None, None
