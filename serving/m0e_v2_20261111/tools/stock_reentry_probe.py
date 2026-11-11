#!/usr/bin/env python3
"""What stock 297e54fd's Muse Spark NVFP4 Marlin hook does when it runs twice on one layer (CPU, no GPU, no weights).

  python3 -I -B serving/m0e_v2_20261111/tools/stock_reentry_probe.py <file: stock 297e54fd muse_spark_nvfp4_moe.py>

SGLang re-runs process_weights_after_loading on every quantized module after an online update (end_weight_update and
update_weights_from_disk call DefaultModelLoader.postprocess_weights). The stock method _process_weights_for_marlin is
executed from the stock file's own source against a stub base class whose process_weights_after_loading stands in for
the Marlin repack (it registers the repacked names, as prepare_moe_nvfp4_layer_for_marlin does). Prints one JSON line:
whether the first call succeeds and what the second call raises.
"""
import ast
import json
import sys
import textwrap

import torch

src = open(sys.argv[1]).read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MuseSparkNvFp4FusedMoEMethod")
meth = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_process_weights_for_marlin")
aliases = next(n for n in cls.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_MARLIN_PARAM_ALIASES")
body = ("class _Base:\n    def process_weights_after_loading(self, layer):\n"
        "        for alias, _ in self._MARLIN_PARAM_ALIASES:\n"
        "            layer.register_parameter(alias, torch.nn.Parameter(torch.zeros(1), requires_grad=False))\n"
        "        return 'repacked'\n\nclass Stock(_Base):\n"
        + textwrap.indent(ast.get_source_segment(src, aliases), "    ") + "\n"
        + textwrap.indent(textwrap.dedent(ast.get_source_segment(src, meth)), "    ") + "\n")
ns = {"torch": torch}
exec(compile(body, "stock_extract", "exec"), ns)
layer = torch.nn.Module()
for _, native in ns["Stock"]._MARLIN_PARAM_ALIASES:
    layer.register_parameter(native, torch.nn.Parameter(torch.zeros(1), requires_grad=False))
first = ns["Stock"]()._process_weights_for_marlin(layer)
natives_left = [n for _, n in ns["Stock"]._MARLIN_PARAM_ALIASES if n in layer._parameters]
try:
    ns["Stock"]()._process_weights_for_marlin(layer)
    second = "returned"
except Exception as exc:  # noqa: BLE001 - recorded
    second = f"{type(exc).__name__}: {exc}"
print(json.dumps({"first_call": first, "natives_left_after_first": natives_left, "second_call": second}))
sys.exit(0)
