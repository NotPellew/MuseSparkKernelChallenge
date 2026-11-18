"""Build distinct coding-context requests from the exact image and official tokenizer."""
import hashlib
import json
from pathlib import Path
import random
import sys

from setup import box,require

N=74160
SEEDS=(5300,6201,6202,6203)
SOURCES=('models/llama.py','models/mixtral.py','models/deepseek_v2.py','models/qwen2.py','models/opt.py',
         'layers/attention/flashattention_backend.py','layers/attention/flashinfer_backend.py',
         'layers/attention/triton_backend.py','layers/layernorm.py','layers/parameter.py',
         'layers/attention/graph_variants.py','layers/vocab_parallel_embedding.py')
def build(src,tokenizer_file,out):
    from tokenizers import Tokenizer
    expected=json.loads((box/'weights.json').read_bytes())['target']['tokenizer.json']['sha256']
    require(hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()==expected,'wrong tokenizer')
    tok=Tokenizer.from_file(str(tokenizer_file))
    encode=lambda text:tok.encode(text,add_special_tokens=False).ids
    files={p:encode('\n\nFile '+p+'\n\n'+(src/p).read_text()) for p in SOURCES}
    end=encode('\n\nUsing this source, identify the tensor layout at each communication boundary and explain how to verify it.')
    inventory={};first=set()
    for seed,verb in zip(SEEDS,('Trace','Compare','Explain','Review')):
        rng=random.Random(seed);order=list(SOURCES);rng.shuffle(order)
        ids=encode(verb+' how this inference server executes a request. Here are the relevant source files.\n')
        for name in order:ids.extend(files[name])
        require(len(ids)>=N and ids[0] not in first,'corpus size or shared first token')
        first.add(ids[0])
        ids=ids[:N-len(end)]+end
        req={'input_ids':ids,'stream':True,'sampling_params':{'temperature':0.7,'top_k':64,'top_p':0.95,'max_new_tokens':220,'ignore_eos':True}}
        body=json.dumps(req,separators=(',',':')).encode()
        (out/f'{seed}.json').write_bytes(body)
        inventory[str(seed)]=hashlib.sha256(body).hexdigest()
    return inventory
if __name__=='__main__':
    folder=Path(sys.argv[3]);folder.mkdir()
    result=build(Path(sys.argv[1]),Path(sys.argv[2]),folder)
    if len(sys.argv)==5 and sys.argv[4]=='--print-golden':print(json.dumps(result,indent=2))
    else:require(result==json.loads((box/'prompts.sha256.json').read_bytes()),'input fingerprint')
