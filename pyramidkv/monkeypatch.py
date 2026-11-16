import transformers

from pyramidkv.llama_model import prepare_inputs_for_generation_llama_new
from pyramidkv.llama_model import LlamaForCausalLM_forward_LAQ, LlamaFlashAttention2_forward_LAQ
from pyramidkv.llama_model import LlamaForCausalLM_forward_LAQ_Tree, LlamaFlashAttention2_forward_LAQ_Tree


def replace_llama(method):
    """Patch transformers' Llama classes for one of the two methods in this package.

    laq     -> Lookahead-SnapKV (Stage-1 SnapKV, pseudo-response, Stage-2 SnapKV)
    laqtree -> AChunkKV (with --lookahead_method adaptivechunkkv --graph_method seedgrow_v2)
    fullkv  -> no compression
    """
    llama = transformers.models.llama.modeling_llama
    if method == "laq":
        print("using LAQ (Lookahead-SnapKV)!")
        llama.LlamaFlashAttention2.forward = LlamaFlashAttention2_forward_LAQ
        llama.LlamaForCausalLM.forward = LlamaForCausalLM_forward_LAQ
    elif method == "laqtree":
        print("using LAQ tree (AChunkKV)!")
        llama.LlamaFlashAttention2.forward = LlamaFlashAttention2_forward_LAQ_Tree
        llama.LlamaForCausalLM.forward = LlamaForCausalLM_forward_LAQ_Tree
    elif method == "fullkv":
        print("using FullKV!")
    else:
        raise ValueError(f"unsupported method {method!r}: use LAQ, laqtree or FullKV")

    if method != "fullkv":
        llama.LlamaForCausalLM.prepare_inputs_for_generation = prepare_inputs_for_generation_llama_new
