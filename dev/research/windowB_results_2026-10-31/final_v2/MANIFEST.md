# MANIFEST: dev/research/windowB_results_2026-10-31/final_v2/ (md5 of every file; label-fix rebuild of final/, see LABEL_FIX_DIFF.md; written by final_v2/tools/diff_final.py)

`final/` stays untouched (the blind reviewers' `table_md5` pin it). `table_md5` in `final_v2/` = md5 of `<table>_agent.csv`; OLD = the pinned value in final/:

| table | `table_md5` v2 | `table_md5` OLD (final/) | changed |
|---|---|---|---|
| bf16 | bf1de8db92c6aafb879a7c36726347f1 | bf1de8db92c6aafb879a7c36726347f1 | no |
| prefill | 0a80f23e2973b05204cb128c4ac6a4ec | 0a80f23e2973b05204cb128c4ac6a4ec | no |
| attention | 5ce6f794eb3d8dee21b8d8b78ff64c71 | 5ce6f794eb3d8dee21b8d8b78ff64c71 | no |
| decode_v2bw4 | 51015ebcb751cb16921d3174fa5d20db | 0b19ef4a15c6aea1a360ea50943f3ee0 | **yes** |
| decode_stack10 | 88a73d1b91436dc2241a87a759368032 | b88c47074488fac6c5e5f87603f3624b | **yes** |
| moe | da9bc8dbfe008aa007c63408467d3613 | da9bc8dbfe008aa007c63408467d3613 | no |

| file | md5 v2 | md5 OLD | bytes v2 |
|---|---|---|---|
| CONTROL_RESULT.txt | 3ad72d8e6c4ec896e0373fed0d8f8a72 | (new) (differs) | 118 |
| LABEL_FIX_DIFF.md | 36b7a4f1eaf7e118c1b7dfbacc33799e | (new) (differs) | 29052 |
| attention_agent.csv | 5ce6f794eb3d8dee21b8d8b78ff64c71 | 5ce6f794eb3d8dee21b8d8b78ff64c71 | 8608 |
| attention_agent.md | 6730e0d58522ff9ceb3b1c081d563d95 | 6730e0d58522ff9ceb3b1c081d563d95 | 6602 |
| attention_checks.json | 9a28d22eec0112082b9f5d8c549261f2 | 9a28d22eec0112082b9f5d8c549261f2 | 4512 |
| attention_numeric.csv | eebe05549b1dec6c6832c7916a152f45 | eebe05549b1dec6c6832c7916a152f45 | 65720 |
| attention_numeric.md | 60363e085afb3e75455bf645b8561e08 | 60363e085afb3e75455bf645b8561e08 | 20478 |
| attention_shape_totals.csv | f9660df8392f6be98f5686054098211e | f9660df8392f6be98f5686054098211e | 5881 |
| bf16_agent.csv | bf1de8db92c6aafb879a7c36726347f1 | bf1de8db92c6aafb879a7c36726347f1 | 16611 |
| bf16_agent.md | 7000bc18ce3ccf2ab003b74069e68629 | 7000bc18ce3ccf2ab003b74069e68629 | 12584 |
| bf16_checks.json | 29e9f4ab36531c3884dedd2a7c63969e | 29e9f4ab36531c3884dedd2a7c63969e | 31010 |
| bf16_numeric.csv | 72d46ea499a241ddc661a1590e432045 | 72d46ea499a241ddc661a1590e432045 | 282800 |
| bf16_numeric.md | 76f1bd07f4a9b68e53b6e147167faefc | 76f1bd07f4a9b68e53b6e147167faefc | 86418 |
| bf16_offset_regression.json | 2d02aaa1595e02f8766a1f936d1829b3 | 2d02aaa1595e02f8766a1f936d1829b3 | 5651 |
| bf16_shape_totals.csv | 0bc673a08043acbdc37be8c2b260a044 | 0bc673a08043acbdc37be8c2b260a044 | 41783 |
| decode_stack10_agent.csv | 88a73d1b91436dc2241a87a759368032 | b88c47074488fac6c5e5f87603f3624b (differs) | 81711 |
| decode_stack10_agent.md | b0a255e6f3c8943ad6b3b078af7d82f8 | 2b9f59bede5a0c99b3ca484bc39f9619 (differs) | 25936 |
| decode_stack10_checks.json | 6e67500ac40e20bffc3d3394fb1cf0fc | 6e67500ac40e20bffc3d3394fb1cf0fc | 9338 |
| decode_stack10_numeric.csv | 59d0393f727cd194f9dd0552106c4232 | 334a2ad097e20a683e3753bf4937df19 (differs) | 654910 |
| decode_stack10_numeric.md | 45dde6c17526d97e3a869080a8a6431b | d3cf8bc9130f477434d49c1e7be11ecd (differs) | 168507 |
| decode_stack10_shape_totals.csv | 6804926cbe129488648fea6afef23738 | 6804926cbe129488648fea6afef23738 | 10434 |
| decode_v2bw4_agent.csv | 51015ebcb751cb16921d3174fa5d20db | 0b19ef4a15c6aea1a360ea50943f3ee0 (differs) | 71241 |
| decode_v2bw4_agent.md | ca3aee322246d509d2bb8cff0be32bc1 | 243b31728157b3ddef3386ac4008bd8c (differs) | 24128 |
| decode_v2bw4_checks.json | f968396867d6ed1ca38c578ab3256d61 | f968396867d6ed1ca38c578ab3256d61 | 9350 |
| decode_v2bw4_numeric.csv | 7d80eaf31357fde2224a52560db35b62 | be5f7ad6d486f3183a8bb8eacb03206b (differs) | 592620 |
| decode_v2bw4_numeric.md | 852caae9bf3639c2bb083c504f7d68c3 | df7a7c6c6299173e058de4eaa88cbefe (differs) | 155792 |
| decode_v2bw4_shape_totals.csv | 4a7ce5333022b0ca2a94975ba93c5fdf | 4a7ce5333022b0ca2a94975ba93c5fdf | 10340 |
| floors_curves.md | 7a36a250ecf5209221cb86953c03243e | 7a36a250ecf5209221cb86953c03243e | 1359 |
| floors_pass_p4.md | 35b83be6b96fb69462441bc1a623abed | 35b83be6b96fb69462441bc1a623abed | 1052 |
| gates.json | cd9fcd3e4854dd23bf034f463d8b3462 | cd9fcd3e4854dd23bf034f463d8b3462 | 33325 |
| moe_agent.csv | da9bc8dbfe008aa007c63408467d3613 | da9bc8dbfe008aa007c63408467d3613 | 18096 |
| moe_agent.md | fac0e4dccc660f634f6ea28f1073baae | fac0e4dccc660f634f6ea28f1073baae | 8435 |
| moe_checks.json | 99a95df25f925dd270ac96ba7dcde3ec | 99a95df25f925dd270ac96ba7dcde3ec | 7289 |
| moe_numeric.csv | 2662c72bf5dff60d7f652565809cd91d | 2662c72bf5dff60d7f652565809cd91d | 102687 |
| moe_numeric.md | 8264543733e3cd48dbeea955708b4360 | 8264543733e3cd48dbeea955708b4360 | 32464 |
| moe_shape_totals.csv | 8cd07032508554edfcc795111bfffeab | 8cd07032508554edfcc795111bfffeab | 7910 |
| p4_status.json | 1325c06b0dc4dd776c9273061ec755c5 | 1325c06b0dc4dd776c9273061ec755c5 | 9439 |
| prefill_agent.csv | 0a80f23e2973b05204cb128c4ac6a4ec | 0a80f23e2973b05204cb128c4ac6a4ec | 62911 |
| prefill_agent.md | 0c5f0c928a29c6cba4f447b6c292813f | 0c5f0c928a29c6cba4f447b6c292813f | 29136 |
| prefill_checks.json | 187c36ef7c42bd778d6b2dcb5aeea7b9 | 187c36ef7c42bd778d6b2dcb5aeea7b9 | 7147 |
| prefill_dropped_share_rows.csv | 18c794daa8d4347ea3a17f44e5bc1989 | 18c794daa8d4347ea3a17f44e5bc1989 | 326128 |
| prefill_numeric.csv | 6f514ad4d0d75d661242651b9c1288b4 | 6f514ad4d0d75d661242651b9c1288b4 | 385976 |
| prefill_numeric.md | c5ccffa5d22306f55aba677ec1e402b3 | c5ccffa5d22306f55aba677ec1e402b3 | 112708 |
| prefill_shape_totals.csv | a714f1819359822e4dbdfa88357600ee | a714f1819359822e4dbdfa88357600ee | 10345 |
