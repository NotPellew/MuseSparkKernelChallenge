"""Count planned launches and nominal private partial traffic for v28 rank-local counts."""
import csv
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
sms = 132
tile_rows = 64
partial_bytes = tile_rows * 256 * 4
leaf_tokens = (24576 - 32 * (tile_rows - 1)) // 8


def partition_changes(jobs, units, phase_cost, epilogue_cost):
    # Enumerate A's CTA starts inside a unit. Use a set because an idle CTA
    # starts at the same stage as its successor on very small final packets.
    unit_cost = 16 * phase_cost + epilogue_cost
    total = jobs * units * unit_cost
    starts = set()
    for cta in range(1, sms):
        unit, within = divmod(total * cta // sms, unit_cost)
        stage = max(0, (within - epilogue_cost) // phase_cost)
        if stage:
            starts.add((unit, stage))
    return len({u for u, _ in starts}), len(starts)


with (packet / 'evidence/floors.csv').open() as src, (packet / 'evidence/scheduled_work.csv').open('w') as dest:
    writer = csv.writer(dest)
    writer.writerow('tokens,set,live_tiles,padded_rows,A_cooperative_calls,B_static_passes,B_active_passes,B_gather_projection_finalize_launches,B_active_projections,split_units,inner_cuts,private_read_plus_write_bytes,swizzled_gather_out_bytes,elided_down_copy_read_plus_write_bytes'.split(','))
    for row in csv.DictReader(src):
        m, tiles, padded = map(int, (row['T'], row['route_tiles'], row['padded_rows']))
        assert padded <= 24576
        passes = 1 << (((m + leaf_tokens - 1) // leaf_tokens) - 1).bit_length()
        split_units = changes = 0
        for i in range(0, tiles, 6):
            for units, phase, epi in ((32,207,80), (16,174,70)):
                splits, cuts = partition_changes(min(6, tiles-i), units, phase, epi)
                split_units += splits
                changes += cuts
        writer.writerow([m, row['set'], tiles, padded, row['launches'], passes, 1, 4 * passes, 2, split_units,
                         changes, 2 * partial_bytes * changes, padded * 4096 * 2, 2 * padded * 4096 * 4])
