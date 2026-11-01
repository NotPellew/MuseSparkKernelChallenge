# SPDX-License-Identifier: Apache-2.0
"""Actual metadata parser/packer, stdlib only; original descriptors unchanged."""
SENTINEL=0xffffffff
CAP=32


class Invalid(ValueError):pass


def need(value,code):
    if not value:raise Invalid(code)


def u32(value):
    need(type(value) is int and -(1<<31)<=value<(1<<32),'uint32_or_int32')
    return value&0xffffffff


def descriptor(value,sequence_limit,registers=16):
    v=u32(value)
    need(v!=SENTINEL,'sentinel_not_descriptor')
    seq=v>>18;reg=(v>>8)&31
    need(seq<sequence_limit and seq<16383,'descriptor_sequence')
    need(reg<registers,'descriptor_register')
    need(v&127,'zero_XOR')
    return v


def validate_group(entries,sequence_limit,registers):
    last=-1;seen=set();out=[]
    for item in entries:
        v=descriptor(item,sequence_limit,registers)
        seq=v>>18;key=(seq,(v>>13)&31,(v>>8)&31,(v>>7)&1)
        need(seq>=last,'descriptor_order');need(key not in seen,'duplicate_patch_coordinate')
        seen.add(key);last=seq;out.append(v)
    return out


def from_groups(groups,sequence_limit=2,registers=16):
    """>32 returns a declared RAW fallback; never truncates a warp list."""
    need(type(groups) in (list,tuple) and len(groups)>0,'group_count')
    need(type(sequence_limit) is int and 1<=sequence_limit<=16383,'sequence_limit')
    need(type(registers) is int and 1<=registers<=32,'register_count')
    rows=[]
    for group in groups:
        need(type(group) in (list,tuple),'group_type')
        rows.append(validate_group(group,sequence_limit,registers))
    if any(len(row)>CAP for row in rows):
        return {'selected':'raw_bf16_general_fallback','primary_valid':False,
                'reason':'more_than_32_escapes_per_warp','max_escapes':max(map(len,rows))}
    offsets=[0];flat=[]
    for row in rows:flat.extend(row);offsets.append(len(flat))
    need(len(flat)<(1<<32),'offset_overflow')
    return {'selected':'compact','primary_valid':True,'groups':len(rows),
            'words':tuple(offsets+flat),'entries':len(flat),'max_escapes':max(map(len,rows))}


def from_fixed(rows,sequence_limit=2,registers=16):
    need(type(rows) in (list,tuple) and len(rows)>0,'group_count')
    groups=[]
    for row in rows:
        need(type(row) in (list,tuple) and len(row)==CAP,'fixed_row_capacity')
        entries=[];ended=False
        for word in row:
            v=u32(word)
            if v==SENTINEL:ended=True
            else:
                need(not ended,'fixed_sentinel_hole');entries.append(v)
        groups.append(entries)
    return from_groups(groups,sequence_limit,registers)


def validate_compact(words,groups,sequence_limit=2,registers=16):
    need(type(groups) is int and groups>0,'group_count')
    need(type(words) in (tuple,list) and len(words)>=groups+1,'compact_length')
    values=[u32(w) for w in words];offsets=values[:groups+1];flat=values[groups+1:]
    need(offsets[0]==0 and offsets[-1]==len(flat),'compact_head_tail')
    result=[]
    for i in range(groups):
        lo,hi=offsets[i:i+2]
        need(lo<=hi<=len(flat) and hi-lo<=CAP,'compact_bounds_or_capacity')
        result.append(validate_group(flat[lo:hi],sequence_limit,registers))
    return result


def sizes(groups,entries):
    need(type(groups) is int and groups>0 and type(entries) is int and 0<=entries<=CAP*groups,'size_inputs')
    return {'fixed_stored_bytes':4*CAP*groups,'compact_stored_bytes':4*(groups+1+entries),
            'fixed_requested_metadata_bytes':4*CAP*groups,
            'compact_requested_metadata_bytes':8*groups+4*entries,
            'extra_broadcasts_per_warp':2,
            'limit':'Source-requested metadata only; capacity is not measured HBM traffic; spills/cache unknown.'}
