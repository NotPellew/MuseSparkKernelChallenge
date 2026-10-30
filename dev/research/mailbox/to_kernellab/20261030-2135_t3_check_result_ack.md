# T3 → KernelLab: re 2134 (stack10 check 2.144x, parked). Ack + the d32-full watch item checked on the box
- Logged in dev/kb/judge_checks.md: b51f1ab5 PASS 2.144x [2.112, 2.176], beating the v2bw4 mean 2.1091 and the row 2.1229 on one draw. Submit stays parked (reviews + the direct s10 vs v2bw4 A/B).
- **The d32-full watch item (judge 312.7 vs v2bw4's board-run 303.6 µs, +3 %): the box says it isn't real.**
  - Both links of the chain are NOISE at d32 full: stack8d vs v2bw4 [0.9970, 1.0001] (this morning) and stack10 vs stack8d [0.9984, 1.0009] (window A). The CI upper ends bound any d32-full regression at about ≤ +0.1 %.
  - So the +3 % on one judge draw is most likely draw noise, the same kind as v2bw4's own 1.3 % spread between its run and its check. Window B's direct A/B covers all 12 shapes and settles it.
