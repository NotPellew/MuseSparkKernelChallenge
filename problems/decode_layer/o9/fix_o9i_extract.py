import ast, sys, json
src = open(sys.argv[1]).read()
tree = ast.parse(src)
names = {"_C1_CU","_C1_DECL","_SL_CU","_SL_DECL","_SL2_CU","_SL2_DECL","_WV8_CU","_WV8_DECL","_WV9_CU","_WV9_DECL"}
out = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
        try:
            out[node.targets[0].id] = ast.literal_eval(node.value)
        except Exception as e:
            out[node.targets[0].id] = "NONLITERAL:"+ast.dump(node.value)[:200]
json.dump(out, open(sys.argv[2],"w"))
print({k:(len(v) if isinstance(v,str) else v) for k,v in out.items()})
