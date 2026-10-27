import os
exec(open('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r6/t_poison8.py').read().replace('M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)', 'M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M); M.LAB = False'))
