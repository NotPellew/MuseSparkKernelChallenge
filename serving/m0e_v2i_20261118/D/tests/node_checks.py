"""Use the original layer/graph fixture, checking capture-time and replay-time dispatch separately."""
from pathlib import Path


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def install(tests):
    here = Path(__file__).resolve().parent
    standin = tests / "standin_wgs.py"
    standin.write_text(standin.read_text() + "\n" + (here / "standin.py").read_text()
                       + "\nStandInExt.wgs_grouped_forward = wgs_grouped_forward\n")
    node = tests / "node_image.py"
    text = replace_once(node.read_text(), "    norm = nn.Identity()\n    fast = runner.FastMoe(",
                        "    norm = nn.Identity()\n    ext.record_counts = True\n    fast = runner.FastMoe(")
    text = replace_once(text, "captured_quiet = len(ext.launches) == n_launch and len(stock_layer.stock_calls) == n_stock",
                        """captured_fast = (n_launch == 12 and len(ext.launches) == n_launch + 4
                         and len(stock_layer.stock_calls) == n_stock)
        warm_counts = [int(row["count"]) for row in ext.launches[:n_launch]]
        replay_counts = []""")
    text = replace_once(text, "same.append(torch.equal(out, eager[k]))",
                        """same.append(torch.equal(out, eager[k]))
            replay_counts.append([int(row["count"]) for row in ext.launches[n_launch:]] == warm_counts[4*k:4*k+4])""")
    text = replace_once(text, "and captured_quiet,", "and captured_fast,")
    text = replace_once(text, "no launch in the capture pass", "four fast leaves recorded during capture, stock deferred")
    text = replace_once(text, 'all(set(L["jobs"]) == {64} and L["local_slot0"] for L in ext.launches)',
                        '''all(replay_counts) and len(ext.launches) == 16 and len(stock_layer.stock_calls) == n_stock + 6
          and sum(n > 0 for n in warm_counts) == 3 and all(row["grouped"] for row in ext.launches)''')
    node.write_text(text)
