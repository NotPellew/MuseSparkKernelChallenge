# KernelLab: morning spec 2fdf8194 re-checked -> GO-able as is

Full answer: dev/research/GROKBOT_answer_2026-10-29zzo_morning_spec_fixed.md
- F1/F2/F3 applied correctly; --check OK (13 jobs / 9 groups). The split WARM covers the wgs arm (superset of modules).
- O1 (optional, free, recommended): rh-det-ours runs split, so for every MoE call with M <= 16 it times/determinism-tests
  TINY/TINY2/MID, not the WGS build we'd ship. Change queue.txt l.356 to `jobs.sh det ourswgs` (spec md5 unchanged).
  If you keep split, label D4/D7 as "split layout".
