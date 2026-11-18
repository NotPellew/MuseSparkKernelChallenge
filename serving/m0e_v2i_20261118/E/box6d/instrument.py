"""Add host NVTX ranges to temporary diagnostic sources, never to an arm's clean run."""
import ast
from pathlib import Path
import sys
from marks_template import install

MODEL = "models/muse_spark.py"
WORKER = "managers/scheduler.py"
SHARD = "layers/layernorm_sp.py"

def annotate(root, arm):
    root = Path(root)/"python/sglang/srt"
    install(root/"models/_box6_marks.py")
    for name in (MODEL, WORKER, SHARD, "layers/linear.py"):
        path = root/name
        if name == SHARD and arm == "stock":
            continue
        source = path.read_text()
        lines = source.splitlines(keepends=True)
        ranges = []
        for owner in ast.parse(source).body:
            if not isinstance(owner, ast.ClassDef):
                continue
            for fn in owner.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                if (owner.name,fn.name) == ("MuseSpark1xDecoderLayer","forward"):
                    ranges.append((fn.body[0].lineno,fn.end_lineno,'f"E/layer/{self.layer_idx}"'))
                    ranges.append((fn.body[0].lineno,fn.end_lineno,'MARK'))
                if (owner.name,fn.name) == ("Scheduler","run_batch"):
                    ranges.append((fn.body[1].lineno,fn.end_lineno,'f"E/rank/{get_parallel().tp_rank}"'))
                    ranges.append((fn.body[1].lineno,fn.end_lineno,'(f"E/chunk/{sum(batch.prefix_lens)}/{sum(batch.extend_lens)}" if batch.forward_mode.is_extend() and batch.extend_lens and batch.prefix_lens is not None else "E/other-forward")'))
                for node in ast.walk(fn):
                    if not isinstance(node,(ast.Assign,ast.Return,ast.Expr)) or node.value is None:
                        continue
                    expr=ast.unparse(node.value)
                    label=None
                    if owner.name=="RowParallelLinear" and fn.name=="forward" and "all_reduce(" in expr:
                        label=repr("E/src/tp_ar")
                    if owner.name=="MuseSpark1xDecoderLayer" and fn.name=="forward":
                        if expr.startswith(("self._fused_attn_boundary(", "self._fused_ffn_boundary(", "self.post_feedforward_residual_gate(")):
                            label=repr("E/src/norm")
                        if expr.startswith("all_gather_norm_residual("): label=repr("E/src/unpool_gather")
                    if owner.name=="MuseSpark1xAttention" and fn.name=="forward":
                        for prefix,group in [("self.qkv_proj(","qkv"),("self.o_proj(","out_proj"),("self.attn(","attention"),("self._fused_o_norm_gate(","norm"),("self._fused_qk_norm(","norm"),("self.rotary_emb(","norm")]:
                            if expr.startswith(prefix):
                                label=repr("E/src/"+group)
                                if group=="attention":
                                    label='f"E/src/attention/{self.layer_idx}"'
                    if owner.name=="MuseSpark1xMoE" and fn.name in ("_forward_experts","_reduce_and_unpool","_forward_tp"):
                        if expr.startswith("self.experts("): label=repr("E/src/experts")
                        if expr.startswith(("self.gate.", "self.gate(", "self._routing_op()(")): label=repr("E/src/router")
                        if expr.startswith(("bf16_gemm_dispatch(", "self.post_expert_proj(", "self.pre_expert_proj(")):
                            label=repr("E/src/unpool" if fn.name=="_reduce_and_unpool" else "E/src/pool")
                        if expr.startswith("tensor_model_parallel_all_reduce("): label=repr("E/src/expert_allreduce")
                        if expr.startswith("_row_shard_gemm("): label=repr("E/src/unpool")
                        if expr.startswith("self.pre_expert_norm("): label=repr("E/src/norm")
                    if owner.name=="MuseSpark1xDecoderLayer" and fn.name=="forward" and expr.startswith("layernorm_sp.all_gather_token_rows("):
                        label=repr("E/src/attn_input_gather")
                    if owner.name=="MuseSpark1xAttention" and expr.startswith("layernorm_sp.reduce_scatter_token_rows("):
                        label=repr("E/src/attn_scatter")
                    if owner.name=="MuseSpark1xMoE" and expr.startswith("layernorm_sp.all_gather_token_rows(hidden_states,"):
                        label=repr("E/src/router_gather")
                    if owner.name=="MuseSpark1xModel" and expr.startswith("layernorm_sp.all_gather_token_rows(hidden_states,"):
                        label=repr("E/src/final_gather")
                    if owner.name=="DFlashWorkerV2":
                        if expr.startswith("self._append_target_hidden_to_draft_kv_by_loc("):
                            label=repr("E/src/draft_kv")
                        if expr.startswith("self.draft_model.project_target_hidden("):
                            label=repr("E/src/draft_fc")
                    if label:
                        ranges.append((node.lineno,node.end_lineno,label))
        for fn in ast.parse(source).body:
            if isinstance(fn,ast.FunctionDef) and fn.name in ("_row_shard_gemm","all_gather_token_rows","reduce_scatter_token_rows"):
                expr={"_row_shard_gemm":'("E/src/pool" if weight.shape[0] == 4096 else "E/src/unpool")',
                      "all_gather_token_rows":'("E/src/pool_gather" if local_rows.shape[-1] == 4096 else "E/src/unpool_gather")',
                      "reduce_scatter_token_rows":'"E/src/expert_scatter"'}[fn.name]
                ranges.append((fn.body[0].lineno,fn.end_lineno,expr))
        assert ranges,(name,arm)
        rendered=[]
        for n,line in enumerate(lines,1):
            active=sum(i < n <= j for i,j,_ in ranges)
            indent=line[:len(line)-len(line.lstrip())]
            for i,j,expr in sorted(ranges,key=lambda r:-r[1]):
                if i == n:
                    scope = "_box6_mark(self.layer_idx, stream)" if expr == "MARK" else "torch.cuda.nvtx.range("+expr+")"
                    rendered.append("    "*active+indent+"with "+scope+":\n")
                    active+=1
            rendered.append("    "*active+line if line.strip() else line)
        result="".join(rendered)
        if name == MODEL:
            result += "\nfrom ._box6_marks import mark as _box6_mark\n"
        compile(result,str(path),"exec")
        path.write_text(result)
        print(name,len(ranges))
if __name__=="__main__":
    annotate(*sys.argv[1:])
