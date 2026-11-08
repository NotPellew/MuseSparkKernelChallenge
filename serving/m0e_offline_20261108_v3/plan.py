CHECKS = ('widths', 'handoffs', 'decode-ka', 'global-scale', 'mutants')
WIDTHS = tuple(sorted(set(tuple(range(1,65)) + tuple(range(8,257,8)) + (385,400,768,1024))))
HANDOFFS = (383,384,385,388,416,417,767,768,769,784,1152)
FAMILIES = ('lut', 'prmt', 'prmt_sc6')
ITEMS = ('L1.r0', 'L59.r2')
MUTANTS = ('bank_byte', 'bank_expert_swap', 'wrong_global_column', 'norm_channel', 'drop_second_route', 'weight_pairing', 'expert_swap')
IMAGE = 'lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a'
PATCH_MD5 = '6afbe2f6bdd6579f4c71f4873abf3877'
CUDA_SHA256 = '2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527'
MIXED_BOUND = 2**-4
BLOCK_BOUNDS = (0.130, 2.70e-3)
# Operational caps only; no performance verdict compares durations.
CAPS = {'widths':360, 'handoffs':180, 'decode-ka':420, 'global-scale':240, 'mutants':180}
def chunks(t):
    return [[min(384,t-i), 'small' if 4 <= min(384,t-i) <= 32 else 'main'] for i in range(0,t,384)]
def allowance(name, now, end):
    return max(0, min(CAPS[name], end-now))
