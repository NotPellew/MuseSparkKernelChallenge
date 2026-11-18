"""Generate a release proposal for a known patch digest before accessing any data."""
import hashlib
from pathlib import Path
import sys

import spec

if len(sys.argv) != 2:
    raise SystemExit("usage: seal.py EXPECTED_B_PATCH_MD5")
if sys.argv[1] in (spec.BASELINE,"111ee0bdf38182c376d220ea38da5e18"):
    raise SystemExit("B2 requires fresh candidate bytes")
if hashlib.md5(spec.B_PATCH.read_bytes()).hexdigest() != sys.argv[1]:
    raise SystemExit("candidate changed")
if hashlib.md5(spec.A_PATCH.read_bytes()).hexdigest() != spec.BASELINE:
    raise SystemExit("fallback changed")
scripts = sorted(list(spec.BOX.glob("*.py")) + list(spec.BOX.glob("*.sh")))
files = scripts + [spec.BOX / n for n in ("PREREG.md","README.md","request.spec")]
files += [spec.A_PATCH,spec.B_PATCH]
v28 = spec.REPO / "serving/m0e_20261116_v28"
files.extend(v28 / s for s in (
    "box/v2e_probe.py","box/realprobe_297e54fd.py","manifest/fetch_plan.json","manifest/fetch_plan_ext.json",
    "manifest/base_297e54fd.md5","manifest/297e54fd_symlinks.tsv"))
files.extend(spec.REPO / s for s in (
    "serving/m0_20261103/box/m0_box.py","serving/m0_20261104_realprobe/box/hfrange.py",
    "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json",
    "serving/m0_20261104_realprobe/manifest/official/config.json",
    "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json",
    "dev/research/timing_table/tools/p4_validity.py"))
manifest = spec.BOX / "SEALED.md5"
manifest.write_text("".join(f"{hashlib.md5(f.read_bytes()).hexdigest()}  {f.relative_to(spec.REPO)}\n" for f in sorted(files)))
digest = hashlib.md5(manifest.read_bytes()).hexdigest()
paths = " ".join(str(f.relative_to(spec.REPO)) for f in files + [manifest])
entry = (spec.BOX / "queue_guard.sh").relative_to(spec.REPO)
(spec.BOX / "queue.txt").write_text(f"#HOLD m0eb2-rank-prefill|78m|x|{paths}|bash {entry} {digest}\n")
print("MOEB_SEAL",digest,len(files))

