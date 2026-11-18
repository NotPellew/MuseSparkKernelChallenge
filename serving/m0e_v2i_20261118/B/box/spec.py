"""Pre-registered measurement cells, arm order and path evidence shared by the two checks."""
from hashlib import md5, sha1
from pathlib import Path
import re

BOX = Path(__file__).resolve().parent
REPO = BOX.parents[3]
A_PATCH = BOX.parents[1] / "patch.diff"
B_PATCH = BOX.parent / "patch.diff"
BASELINE = "fcaab758fcb8a0f8a6a2bd56aabc2bee"
ITEM = {"layer": 59, "rank": 0, "tag": "L59.r0"}
SIZES = (8192, 16384)
SETS = ("R", "U", "S")
CELLS = tuple(f"{size}-{rs}" for size in SIZES for rs in SETS)
ORDERS = ("A C B", "B C A", "C B A", "A B C", "B A C", "C A B")
REPS = 768
EAGER_REPS = 24
PROFILE_REPS = 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def patch_for(arm):
    require(arm in ("A", "C", "B"), "unknown candidate")
    return B_PATCH if arm == "B" else A_PATCH


def patch_files(arm):
    patch = patch_for(arm).read_text()
    hashes = {}
    for block in re.split("^diff --git ", patch, flags=re.MULTILINE)[1:]:
        rel = block.splitlines()[0].split(" b/", 1)[1]
        match = re.search(r"^index [0-9a-f]+\.\.([0-9a-f]+)", block, re.MULTILINE)
        require(match and rel.startswith("python/sglang/") and rel not in hashes, "unexpected diff format")
        hashes[rel] = match[1]
    require(len(hashes) >= 19, "incomplete patch")
    return hashes


def installed_hashes(root, arm):
    hashes = {}
    for rel in patch_files(arm):
        data = (root / rel).read_bytes()
        hashes[rel] = sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    return hashes


def check_identity(row, arm):
    patch = patch_for(arm)
    require(row["patch"] == md5(patch.read_bytes()).hexdigest(), f"{arm} patch identity")
    require(arm == "B" or row["patch"] == BASELINE, "A seal")
    wanted = patch_files(arm)
    require(set(row["files"]) == set(wanted), "tree inventory")
    for path, prefix in wanted.items():
        require(re.fullmatch("[0-9a-f]{40}", row["files"][path]) and row["files"][path].startswith(prefix),
                f"installed blob mismatch {path}")


def leaf_count(size):
    leaves = 1
    while ((size+leaves-1)//leaves)*8 + 32*63 > 24576:
        leaves *= 2
    return leaves


def check_grouped_owners(size, counts, owner_lists):
    # These pre-registered fixtures all fit the original A root.  B2 must
    # store this pass at its leftmost possible leaf and skip every other leaf.
    wanted = [expert for expert,c in enumerate(counts) for _ in range((c+63)//64)]
    require(0 < len(wanted)*64 <= 24576, "fixture exceeds original A root capacity")
    require(owner_lists == [wanted] + [[] for _ in range(leaf_count(size)-1)], "B active tiles/padded expert order")


def check_path(arm, key, cell):
    size = int(key.split("-")[0])
    path = cell["path"]
    counts = cell["counts"]
    require(len(counts) == 32 and all(type(x) is int and 0 <= x <= size for x in counts), "route counts")
    padded = sum((c + 63) // 64 * 64 for c in counts)
    require(0 < padded <= 24576, "fixture must use the unsplit A path")
    require(path["eligible"] is True and path["admitted"] is True and path["regroup_failed"] == []
            and path["node"] is True and path["local_start"] == 0, "wrong serving path")
    require(path["segments"] == 2 and path["breaks"] == 1, "wrong graph boundary")
    if arm == "B":
        require(path["legacy_rows"] == [] and path["grouped_rows"] == [size]*leaf_count(size), "B fallback or wrong dyadic leaves")
        check_grouped_owners(size,counts,path["grouped_owners"])
    else:
        sizes = [min(384, padded - start) for start in range(0, padded, 384)]
        require(path["legacy_rows"] == sizes and path["grouped_rows"] == [] and path["grouped_owners"] == [], "A path or padding")

