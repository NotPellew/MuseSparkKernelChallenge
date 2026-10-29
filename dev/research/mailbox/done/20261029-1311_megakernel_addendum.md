
## Addendum 13:11 CET (Yannic)
It does NOT have to be one megakernel. Two or three kernels are fine, whatever optimizes best.
Treat the kernel boundaries as a design variable: e.g. [qkv+attention] | [glue+MoE+unpooler],
or [qkv+attention+glue] | [MoE] | [unpooler], etc. Rank the candidate partitions by estimated
score vs build risk. Yannic is open to experimenting here.
