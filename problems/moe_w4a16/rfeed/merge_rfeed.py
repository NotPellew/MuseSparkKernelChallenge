"""Merge independent R-FEED block JSONs; RFEED_MERGE_NO_LEGACY=1 excludes 0067."""
import json
import os
import pathlib
import sys

LEGACY = {
    1: 0.99935, 16: 0.99961, 32: 0.99495, 8: 0.99722, 128: 1.00124,
    256: 1.00151, 17: 1.00452, 24: 1.00576, 33: 1.00069, 64: 1.00018,
}


def main():
    output = pathlib.Path(sys.argv[1])
    paths = [pathlib.Path(p) for p in sys.argv[2:]]
    docs = [json.loads(p.read_text()) for p in paths]
    include_legacy = os.environ.get("RFEED_MERGE_NO_LEGACY") != "1"
    legacy = {str(bs): {"A": [1.0], "B": [ratio]} for bs, ratio in LEGACY.items()}
    blocks = ([legacy] if include_legacy else []) + [d["shapes"] for d in docs]
    aa_blocks = [d["aa"] for d in docs]
    result = {
        "blocks": blocks,
        "weights": {str(bs): (60 if bs in (1, 8, 16, 32, 128, 256) else 1)
                    for bs in (1, 16, 32, 8, 128, 256, 17, 24, 33, 64)},
        "aa": {"blocks": aa_blocks},
        "provenance": {
            "legacy": "0067-rfeed-ns4-ab2 summary block" if include_legacy else "disabled (K6/hard3-only blocks)",
            "new_blocks": [d["block"] for d in docs],
            "correctness": [d.get("correctness", []) for d in docs],
        },
    }
    output.write_text(json.dumps(result, indent=1))
    print(f"wrote {output}: {len(blocks)} A/B blocks, {len(aa_blocks)} A/A blocks")


if __name__ == "__main__":
    main()
