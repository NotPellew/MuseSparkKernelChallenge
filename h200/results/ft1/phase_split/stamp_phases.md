# FT-1 stamp phases (rule 8: a stamp row counts only if |A/A| <= 1 % of the shape total)

| problem | shape | source | unstamped us | stamped us | A/A us | A/A % | counts | P1 cand clean us |
|---|---|---|---|---|---|---|---|---|
| decode | T1 | stamps_s10 | 71.600 | 71.984 | +0.384 | +0.54 | yes | 68.064 |
| decode | T8 | stamps_s10 | 102.560 | 102.240 | -0.320 | -0.31 | yes | 105.952 |
| decode | T16 | stamps_s10 | 131.856 | 132.272 | +0.416 | +0.32 | yes | 141.856 |
| moe | bs1 | stp_*.json | 31.008 | 32.136 | +1.184 | +3.82 | NO (shown, no gain) |  |
| moe | bs8 | stp_*.json | 47.016 | 48.240 | +1.496 | +3.18 | NO (shown, no gain) |  |
| moe | bs16 | stp_*.json | 115.720 | 119.472 | +3.744 | +3.24 | NO (shown, no gain) |  |

## Warnings

- none
