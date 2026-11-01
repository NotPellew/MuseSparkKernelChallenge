# SPDX-License-Identifier: Apache-2.0
"""Read the pinned baseline as data only. Never import/exec its module."""
import ast
import base64
import hashlib
from pathlib import Path
import zlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
CANDIDATE=ROOT/'dev/r13_hybrid/cand_r13_hybrid_frozen.py'
CANDIDATE_SHA='bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d'
V18_SHA='111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44'
TEMPLATE_SHA='f650b5599bfce28766252d5bdef5ff6b944bfe244f6041b9c0ad21977284e025'
PACKER_NAMES=('v18s_units','v18s_to_i16','v18s_to_i32','v18s_bf16_bytes',
 'v18s_c12_bytes','v18s_c12_unpack','v18s_table','v18s_pack_format','v18s_geometry','v18s_stream')


def sha(data):return hashlib.sha256(data).hexdigest()


def inputs():
    raw=CANDIDATE.read_bytes()
    if sha(raw)!=CANDIDATE_SHA:raise ValueError('candidate_pin')
    constants={}
    for n in ast.parse(raw).body:
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Name) and t.id in ('_HYB_V18_B64','_HYB_V18_SHA','_HYB_LICENSE'):
                    constants[t.id]=ast.literal_eval(n.value)
    source=zlib.decompress(base64.b64decode(constants['_HYB_V18_B64']))
    if sha(source)!=V18_SHA or constants['_HYB_V18_SHA']!=V18_SHA:raise ValueError('v18_pin')
    text=source.decode();tree=ast.parse(text);template=None;functions={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='V18S_CUDA_TEMPLATE' for t in n.targets):
            if not isinstance(n.value,ast.Call) or not isinstance(n.value.func,ast.Name) or n.value.func.id!='_zsrc':raise ValueError('template_AST')
            template=zlib.decompress(base64.b64decode(ast.literal_eval(n.value.args[0]))).decode()
        if isinstance(n,ast.FunctionDef) and n.name in PACKER_NAMES:
            if n.decorator_list:raise ValueError('packer_decorator')
            functions[n.name]=ast.get_source_segment(text,n)
    if template is None or sha(template.encode())!=TEMPLATE_SHA:raise ValueError('template_pin')
    if set(functions)!=set(PACKER_NAMES):raise ValueError('packer_function_set')
    return template,functions,constants['_HYB_LICENSE']


def packer_source():
    _,functions,license_text=inputs()
    return ('# Extracted original MIT functions; no module initialization/build.\n'+
            ''.join('# '+line+'\n' for line in license_text.splitlines())+
            'from __future__ import annotations\nV18S_SIGN_POS=(3,19,7,23,11,27,15,31)\nV18S_ESC_CAP=32\n\n'+
            '\n\n'.join(functions[n] for n in PACKER_NAMES)+'\n')
