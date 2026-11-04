import ctypes as C, glob, sys
lib = C.CDLL(glob.glob('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13')[0])
lib.cublasLtGetVersion.restype = C.c_size_t
print("cublasLt version", lib.cublasLtGetVersion())
class Algo(C.Structure): _fields_ = [("data", C.c_uint64 * 8)]
names = {0:"ID",1:"TILE_ID",2:"SPLITK_NUM",3:"REDUCTION_SCHEME",4:"CTA_SWIZZLING",5:"CUSTOM_OPTION",6:"STAGES_ID",7:"INNER_SHAPE_ID",8:"CLUSTER_SHAPE_ID"}
picks = {
 ("pr",256): [785979015234, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292057776128, 0],
 ("pr",128): [575525617730, 4294967331, 0, 1970324836974598, 558779540176897, 60129542158, 292057776128, 0],
 ("o",256): [85899345986, 4294967331, 0, 1407374883553286, 558779540176897, 60129542158, 292058693646, 0],
 ("un",256): [85899345986, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646, 0],
 ("un",128): [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0],
 ("qkv",128): [395136991298, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158, 292058693646, 0],
 ("o",128): [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0],
}
for k, w in picks.items():
    a = Algo((C.c_uint64*8)(*w)); row = {}
    for attr in range(9):
        sz = 2 if attr in (7, 8) else 4
        buf = (C.c_uint16 if sz == 2 else C.c_uint32)(0); wr = C.c_size_t(0)
        rc = lib.cublasLtMatmulAlgoConfigGetAttribute(C.byref(a), attr, C.byref(buf), C.c_size_t(sz), C.byref(wr))
        row[names[attr]] = buf.value if rc == 0 else f"rc{rc}"
    print(k, row)
