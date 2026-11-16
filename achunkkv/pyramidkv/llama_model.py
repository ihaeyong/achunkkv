import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from typing import Dict, List, Optional, Tuple, Union
import torch.nn.functional as F
import warnings
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.modeling_outputs import BaseModelOutputWithPast,CausalLMOutputWithPast
from transformers.utils import (
    logging,
)
import math
from flash_attn import flash_attn_func, flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

logger = logging.get_logger(__name__)

def _flash_attention_forward(
    self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
):
    """
    Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
    first unpad the input, then computes the attention scores and pad the final attention scores.

    Args:
        query_states (`torch.Tensor`):
            Input query states to be passed to Flash Attention API
        key_states (`torch.Tensor`):
            Input key states to be passed to Flash Attention API
        value_states (`torch.Tensor`):
            Input value states to be passed to Flash Attention API
        attention_mask (`torch.Tensor`):
            The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
            position of padding tokens and 1 for the position of non-padding tokens.
        dropout (`float`):
            Attention dropout
        softmax_scale (`float`, *optional*):
            The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
    """
    if not self._flash_attn_uses_top_left_mask:
        causal = self.is_causal
    else:
        # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in LlamaFlashAttention2 __init__.
        causal = self.is_causal and query_length != 1

    # Contains at least one padding token in the sequence
    if attention_mask is not None:
        batch_size = query_states.shape[0]
        query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = self._upad_input(
            query_states, key_states, value_states, attention_mask, query_length
        )

        cu_seqlens_q, cu_seqlens_k = cu_seq_lens
        max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

        attn_output_unpad = flash_attn_varlen_func(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_in_batch_q,
            max_seqlen_k=max_seqlen_in_batch_k,
            dropout_p=dropout,
            softmax_scale=softmax_scale,
            causal=causal,
        )

        attn_output = pad_input(attn_output_unpad, indices_q, batch_size, query_length)
    else:
        attn_output = flash_attn_func(
            query_states, key_states, value_states, dropout, softmax_scale=softmax_scale, causal=causal
        )

    # if self.layer_idx == 0:
    #     import pdb; pdb.set_trace()

    return attn_output


from transformers.models.llama.modeling_llama import  StaticCache
def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask: torch.Tensor,
    sequence_length: int,
    target_length: int,
    dtype: torch.dtype,
    device: torch.device,
    min_dtype: float,
    cache_position: torch.Tensor,
    batch_size: int,
):
    """
    Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
    `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

    Args:
        attention_mask (`torch.Tensor`):
            A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
        sequence_length (`int`):
            The sequence length being processed.
        target_length (`int`):
            The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
        dtype (`torch.dtype`):
            The dtype to use for the 4D attention mask.
        device (`torch.device`):
            The device to plcae the 4D attention mask on.
        min_dtype (`float`):
            The minimum value representable with the dtype `dtype`.
        cache_position (`torch.Tensor`):
            Indices depicting the position of the input sequence tokens in the sequence.
        batch_size (`torch.Tensor`):
            Batch size.
    """
    if attention_mask is not None and attention_mask.dim() == 4:
        # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
        causal_mask = attention_mask
    else:
        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )

    return causal_mask
def prepare_inputs_for_generation_llama_new(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        if not isinstance(past_key_values, tuple):
            if len(past_key_values.key_cache) == 0:
                for layer in self.model.layers:
                    layer.self_attn.kv_seq_len = 0

        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            # The clone here is for the same reason as for `position_ids`.
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
            if model_inputs["inputs_embeds"] is not None:
                batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
                device = model_inputs["inputs_embeds"].device
            else:
                batch_size, sequence_length = model_inputs["input_ids"].shape
                device = model_inputs["input_ids"].device

            dtype = self.lm_head.weight.dtype
            min_dtype = torch.finfo(dtype).min

            attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
                attention_mask,
                sequence_length=sequence_length,
                target_length=past_key_values.get_max_length(),
                dtype=dtype,
                device=device,
                min_dtype=min_dtype,
                cache_position=cache_position,
                batch_size=batch_size,
            )

        # import pdb;pdb.set_trace()

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        return model_inputs


def LlamaFlashAttention2_forward_LAQ(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.45
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()
    # init_snapkv(self)

    if self.config.pretraining_tp > 1:
        key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
        query_slices = self.q_proj.weight.split(
            (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
        )
        key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
        value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

        query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
        query_states = torch.cat(query_states, dim=-1)

        key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
        key_states = torch.cat(key_states, dim=-1)

        value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
        value_states = torch.cat(value_states, dim=-1)

    else:
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    
    kv_seq_len = key_states.shape[-2]
    # if past_key_value is not None:
    #     kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        if hasattr(self, "kv_seq_len"): 
            if self.kv_seq_len != 0:
                kv_seq_len += self.kv_seq_len
            else:
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        else:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    # print(position_embeddings)
    # input()

    if position_embeddings is None:
        logger.warning_once(
            "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
            "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
            "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.45 `position_ids` will be "
            "removed and `position_embeddings` will be mandatory."
        )
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    if past_key_value is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}

        self.kv_seq_len += q_len
        if isinstance(past_key_value, DynamicCache):
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        else:
            key_states, value_states = past_key_value.update(query_states, key_states, value_states, self.layer_idx, self.config.window_size, cache_kwargs)
        
        
        past_key_value._seen_tokens=self.kv_seq_len


    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    dropout_rate = self.attention_dropout if self.training else 0.0

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (LlamaRMSNorm handles it correctly)

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        # Handle the case where the model is quantized
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        logger.warning_once(
            f"The input hidden states seems to be silently casted in float32, this might be related to"
            f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
            f" {target_dtype}."
        )

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    attn_output = _flash_attention_forward(
        self, query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
    )

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def LlamaFlashAttention2_forward_LAQ_Tree(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.45
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    
    def update_best_kv(past_key_values, query_states, layer_idx, query_size=16, dr_th=0.55):

        full_k     = past_key_values.key_cache[layer_idx]
        full_v     = past_key_values.value_cache[layer_idx]
        
        seq_len    = full_k.shape[-2]
        q_len      = query_states.shape[-2]

        tree_cache = past_key_values.tree_kv_managers[layer_idx]
        current_id = tree_cache.current_id

        # ---------------------------------------------------------------
        # 1. Query Buffering (Decode 단계에서만 동작)
        # ---------------------------------------------------------------
        if q_len == 1:
            if not hasattr(tree_cache, "query_buffer"):
                tree_cache.query_buffer = []
            tree_cache.query_buffer.append(query_states.detach())

        # ---------------------------------------------------------------
        # 2. query_size개 모였을 때 drift 감지 실행
        # ---------------------------------------------------------------
        if hasattr(tree_cache, "query_buffer") and len(tree_cache.query_buffer) == query_size:

            stacked_queries = torch.cat(tree_cache.query_buffer, dim=-2)  # [bsz, h, query_size, d]

            head_dim     = stacked_queries.shape[-1]
            num_q_heads  = stacked_queries.shape[1]
            num_kv_heads = full_k.shape[1]

            num_key_value_groups = num_q_heads // num_kv_heads
            if num_key_value_groups > 1:
                full_k_expanded = full_k.repeat_interleave(num_key_value_groups, dim=1)
            else:
                full_k_expanded = full_k

            attn_w      = F.softmax(
                torch.matmul(stacked_queries, full_k_expanded.transpose(-2, -1)) / math.sqrt(head_dim),
                dim=-1
            )
            attn_w_fp32 = attn_w.to(torch.float32)
            entropy     = -(attn_w_fp32 * (attn_w_fp32 + 1e-9).log()).sum(dim=-1).mean().item()
            max_entropy = math.log(full_k.shape[-2])
            drift_ratio = entropy / max_entropy

            print(f"  [Layer {layer_idx}] decode drift={drift_ratio:.3f}", end="\n")

            # ---------------------------------------------------------------
            # 3. drift 감지 시 조치
            # ---------------------------------------------------------------
            if drift_ratio > dr_th:

                # -------------------------------------------------------
                # 조치 1: stacked_queries로 안정적 채점
                #   query 1개보다 query_size개 누적이 더 신뢰도 높음
                # -------------------------------------------------------
                new_id, new_128_k, new_128_v = tree_cache.retrieve_best_128_kv_optimized(
                    stacked_queries
                )

                if new_id != current_id:

                    # -------------------------------------------------------
                    # 조치 2: 교체 전 품질 검증
                    #   new_entropy < old_entropy 일 때만 교체
                    # -------------------------------------------------------
                    old_attn    = F.softmax(
                        torch.matmul(stacked_queries, full_k_expanded.transpose(-2, -1))
                        / math.sqrt(head_dim), dim=-1
                    ).to(torch.float32)
                    old_entropy = -(old_attn * (old_attn + 1e-9).log()).sum(dim=-1).mean().item()

                    # 새 KV도 GQA 확장 적용
                    num_new_kv_heads = new_128_k.shape[1]
                    num_new_groups   = num_q_heads // num_new_kv_heads
                    new_k_expanded   = new_128_k.repeat_interleave(num_new_groups, dim=1) \
                                    if num_new_groups > 1 else new_128_k

                    new_attn    = F.softmax(
                        torch.matmul(stacked_queries, new_k_expanded.transpose(-2, -1))
                        / math.sqrt(head_dim), dim=-1
                    ).to(torch.float32)
                    new_entropy = -(new_attn * (new_attn + 1e-9).log()).sum(dim=-1).mean().item()

                    if new_entropy < old_entropy:
                        print(f" → 🔄 교체: [{current_id}] → [{new_id}] "
                            f"(entropy {old_entropy:.3f} → {new_entropy:.3f})")

                        # 앞단 128개만 교체, decode 생성 토큰 유지
                        decode_len = full_k.shape[-2] - tree_cache.max_capacity_prompt
                        if decode_len > 0:
                            decode_k = full_k[..., tree_cache.max_capacity_prompt:, :]
                            decode_v = full_v[..., tree_cache.max_capacity_prompt:, :]
                            past_key_values.key_cache[layer_idx]   = torch.cat([new_128_k, decode_k], dim=-2)
                            past_key_values.value_cache[layer_idx] = torch.cat([new_128_v, decode_v], dim=-2)
                        else:
                            past_key_values.key_cache[layer_idx]   = new_128_k
                            past_key_values.value_cache[layer_idx] = new_128_v

                        tree_cache.current_id = new_id
                        tree_cache.current_k  = new_128_k
                        tree_cache.current_v  = new_128_v

                    else:
                        print(f" → ✋ 검증 실패, 유지: [{current_id}] "
                            f"(entropy {old_entropy:.3f} vs {new_entropy:.3f})")
                else:
                    print(f" → ✋ 동일 KV, 유지: [{current_id}]")

            # ---------------------------------------------------------------
            # 4. 버퍼 비우기
            # ---------------------------------------------------------------
            tree_cache.query_buffer.clear()

        return past_key_values


    bsz, q_len, _ = hidden_states.size()
    # init_snapkv(self)

    if self.config.pretraining_tp > 1:
        key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
        query_slices = self.q_proj.weight.split(
            (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
        )
        key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
        value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

        query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
        query_states = torch.cat(query_states, dim=-1)

        key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
        key_states = torch.cat(key_states, dim=-1)

        value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
        value_states = torch.cat(value_states, dim=-1)

    else:
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    
    kv_seq_len = key_states.shape[-2]
    # if past_key_value is not None:
    #     kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        if hasattr(self, "kv_seq_len"): 
            if self.kv_seq_len != 0:
                kv_seq_len += self.kv_seq_len
            else:
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        else:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    # print(position_embeddings)
    # input()

    if position_embeddings is None:
        logger.warning_once(
            "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
            "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
            "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.45 `position_ids` will be "
            "removed and `position_embeddings` will be mandatory."
        )
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    if past_key_value is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}

        self.kv_seq_len += q_len
        if isinstance(past_key_value, DynamicCache):
            # past_key_value = update_best_kv(past_key_value, query_states, self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        else:
            key_states, value_states = past_key_value.update(query_states, key_states, value_states, self.layer_idx, self.config.window_size, cache_kwargs)
        
        
        past_key_value._seen_tokens=self.kv_seq_len


    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    dropout_rate = self.attention_dropout if self.training else 0.0

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (LlamaRMSNorm handles it correctly)

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        # Handle the case where the model is quantized
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        logger.warning_once(
            f"The input hidden states seems to be silently casted in float32, this might be related to"
            f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
            f" {target_dtype}."
        )

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    attn_output = _flash_attention_forward(
        self, query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
    )

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value

def get_softmax_max_tokenid(logits, tokenizer):
    # print(logits.shape)
    new_logits = logits[:, -1, :].softmax(-1)
    confidence, idx = torch.max(new_logits, dim=-1)
    return idx


from pyramidkv.pyramidkv_utils import SnapKVCluster, StreamingLLMKVCluster, H2OKVCluster, PyramidKVCluster, AdaptivePyramidKVCluster, AdaptiveChunkKVCluster
from pyramidkv.pyramidkv_utils import DynamicCache_LAQ, DynamicCache_LAQ_Tree
from transformers.cache_utils import DynamicCache
import time

# =========================================================================
# adaptive_pyramidkv 전역 budget allocator
#   total = (max_cap - window) * num_layers 를 레이어별 demand 에 비례 배분.
#   - 총합 보존(가용 토큰·per-layer cap 한도 내), per-layer 최소 보장(min_keep).
#   - gamma: 0=균일(snapkv 동치), 1=비례, >1=집중도 큰 레이어에 더 몰아줌.
# =========================================================================
def _allocate_budgets(demands, total, caps, gamma=1.0, min_keep=1, max_per_layer=None):
    N = len(demands)
    if N == 0:
        return []
    if max_per_layer is not None:                      # beta 기반 per-layer 상한 (cap)
        caps = [min(c, int(max_per_layer)) for c in caps]
    total = int(min(total, sum(caps)))                 # 가용 토큰 초과 방지
    min_keep = max(0, min(int(min_keep), total // N))   # float beta 대비 int 캐스팅
    budgets = [min(min_keep, c) for c in caps]          # 1) 레이어별 최소 보장
    remaining = total - sum(budgets)
    if remaining > 0:                                   # 2) 나머지를 demand^gamma 비례 배분
        room = [caps[i] - budgets[i] for i in range(N)]
        w = [(max(demands[i], 1e-9) ** gamma) if room[i] > 0 else 0.0 for i in range(N)]
        sw = sum(w) or 1.0
        for i in range(N):
            budgets[i] += min(int(remaining * w[i] / sw), room[i])
    # 3) 반올림/cap drift 보정 — demand 큰 레이어부터 +1
    diff = total - sum(budgets)
    order = sorted(range(N), key=lambda i: demands[i], reverse=True)
    while diff > 0:
        progressed = False
        for i in order:
            if diff <= 0:
                break
            if budgets[i] < caps[i]:
                budgets[i] += 1
                diff -= 1
                progressed = True
        if not progressed:
            break
    return budgets


def _conserve_round(vals, total, caps, floor=1):
    """float per-layer 값을 정수로 반올림하되 합 == total(≤ Σcaps), 각 ∈ [floor, cap]."""
    N = len(vals)
    if N == 0:
        return []
    total = int(min(total, sum(caps)))
    floor = max(0, min(int(floor), total // N))
    b = [max(floor, min(int(round(v)), caps[i])) for i, v in enumerate(vals)]
    order = sorted(range(N), key=lambda i: vals[i], reverse=True)   # 큰 값부터 +, 작은 값부터 −
    diff = total - sum(b)
    while diff > 0:                                                 # 부족분 추가
        prog = False
        for i in order:
            if diff <= 0:
                break
            if b[i] < caps[i]:
                b[i] += 1; diff -= 1; prog = True
        if not prog:
            break
    while diff < 0:                                                 # 초과분 회수
        prog = False
        for i in reversed(order):
            if diff >= 0:
                break
            if b[i] > floor:
                b[i] -= 1; diff += 1; prog = True
        if not prog:
            break
    return b


def _pyramid_layer_budget(B, beta, layer_idx, N):
    """PyramidKV 레이어별 budget (deterministic). budget ∈ [B//beta, 2B - B//beta].
       steps 를 float 로 두어 끝 레이어가 min_num 에 닿게 함 → 레이어 평균 = B (총합 = B·N)."""
    min_num = max(1, int(B // max(beta, 1)))
    max_num = max(min_num, int(2 * B - B // max(beta, 1)))
    if N <= 1:
        return max_num
    steps = (max_num - min_num) / (N - 1)        # float: 평균이 정확히 B 가 되도록
    return int(max(min_num, round(max_num - layer_idx * steps)))


def _beta_final_stats(cum_vote, B, votes_list=None):
    """Stage-1 consensus 로부터 task 변별용 후보 통계들을 모두 계산해 dict 로 반환.
       모두 '분산/불일치 ↑ = multi-doc 류' 방향(클수록 가파른 pyramid 선호). L 스케일에 강건하도록 정규화.
         coverage → N_eff/L (유효 토큰 비율; L 정규화)
         entropy  → 정규화 엔트로피 H/logL ∈ [0,1]
         topmass  → 1 − (top-B vote 질량/전체)  (flat budget B 가 consensus 를 못 담는 정도)
         gini     → 1 − Gini(집중도의 역). 분산↑→큼
         xlayer   → 1 − 평균 인접레이어 top-B Jaccard (레이어 간 선택 불일치). pyramid 효용 직접 측정"""
    out = {}
    if cum_vote is None:
        return out
    v = cum_vote.detach().float().clamp(min=0.0)
    if v.dim() > 1:
        v = v.mean(dim=0)                                   # [L]
    total = float(v.sum()); L = int(v.numel())
    if total <= 0.0 or L <= 1:
        return out
    p = v / total
    # coverage: 유효 토큰 비율 (작을수록 집중)
    n_eff = (total * total) / float(v.pow(2).sum() + 1e-9)
    out['coverage'] = n_eff / float(L)
    # entropy (정규화)
    out['entropy'] = float(-(p * (p + 1e-12).log()).sum()) / math.log(L)
    # topmass: flat budget B 가 못 담는 질량
    k = max(1, min(int(B), L))
    out['topmass'] = 1.0 - float(v.topk(k).values.sum() / total)
    # gini (집중도) → 분산도로 변환(1-gini 가 아니라 gini 자체가 집중↑; 분산도 = 1-gini)
    sv, _ = torch.sort(v)
    idx = torch.arange(1, L + 1, device=v.device, dtype=v.dtype)
    gini = float((2.0 * (idx * sv).sum()) / (L * sv.sum() + 1e-9) - (L + 1.0) / L)  # ∈[0,1], 집중↑
    out['gini'] = 1.0 - gini                                # 분산도
    # xlayer: 인접 레이어 top-B 선택 불일치 (Jaccard 평균의 보수)
    if votes_list is not None and len(votes_list) >= 2:
        tops = []
        for lv in votes_list:
            lvv = lv.detach().float()
            if lvv.dim() > 1: lvv = lvv.mean(dim=0)
            kk = max(1, min(int(B), lvv.numel()))
            tops.append(set(lvv.topk(kk).indices.tolist()))
        jac = []
        for a, b in zip(tops[:-1], tops[1:]):
            u = len(a | b)
            jac.append((len(a & b) / u) if u > 0 else 0.0)
        out['xlayer'] = 1.0 - (sum(jac) / len(jac))         # 불일치도
    return out


# stat 별 calibration 기본 창 (raw → s 정규화). 실데이터 probe 로 조정 권장.
_BF_DEFAULT_CALIB = {
    'coverage': (0.02, 0.20),   # N_eff/L: 집중(작음)~분산(큼)
    'entropy':  (0.40, 0.80),
    'topmass':  (0.20, 0.70),
    'gini':     (0.30, 0.70),
    'xlayer':   (0.30, 0.80),
}


# ===========================================================================
# Consensus-Adaptive KV Budget (per-input, 평균 보존)
#   probe 로 전역 μ,σ 를 저장(calib json) → 본실행에서 z-score → cap_eff 결정.
#   순차 데이터셋이라 런타임 running-mean 은 현재 dataset 만 추종(부적합) → 고정 μ,σ 사용.
# ===========================================================================
_BF_GLOBAL = {}   # stat_key -> {n, mean, M2}  (Welford, 전역 분포)


_BF_RAWS = {}   # stat_key -> [raw,...]  (probe, quantile 매핑용 분포)


def _bf_update_global(stat_key, raw):
    g = _BF_GLOBAL.setdefault(stat_key, {'n': 0, 'mean': 0.0, 'M2': 0.0})
    g['n'] += 1
    d = raw - g['mean']
    g['mean'] += d / g['n']
    g['M2'] += d * (raw - g['mean'])
    _BF_RAWS.setdefault(stat_key, []).append(float(raw))


def _bf_global_musigma(stat_key):
    g = _BF_GLOBAL.get(stat_key)
    if not g or g['n'] < 2:
        return None
    sigma = math.sqrt(g['M2'] / (g['n'] - 1))
    return g['mean'], (sigma if sigma > 1e-9 else 1.0)


def _bf_write_calib(path, stat_key):
    """probe 전역 μ,σ + 분위수(P0..P100) 를 json 으로 저장 (본실행이 로드).
       분위수는 quantile 매핑(정확한 평균 보존)에 사용."""
    ms = _bf_global_musigma(stat_key)
    raws = _BF_RAWS.get(stat_key, [])
    if ms is None or not path or len(raws) < 2:
        return
    import os, json
    import numpy as np
    try:
        q = np.percentile(np.asarray(raws, dtype=float), list(range(0, 101))).tolist()  # P0..P100
        d = {}
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
        d[stat_key] = {'mu': ms[0], 'sigma': ms[1], 'n': _BF_GLOBAL[stat_key]['n'], 'quantiles': q}
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(d, f, indent=2)
    except Exception:
        pass


def _bf_load_calib(path, stat_key):
    """calib dict 반환 {'mu','sigma','quantiles'} 또는 None."""
    if not path:
        return None
    import os, json
    try:
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            if stat_key in d:
                return d[stat_key]
    except Exception:
        pass
    return None


def _bf_percentile(raw, calib):
    """raw → 전역 분포 백분위 p ∈ [0,1] (calib quantiles 우선, 없으면 z→Φ 근사, 둘 다 없으면 0.5)."""
    if calib and 'quantiles' in calib:
        import numpy as np
        q = np.asarray(calib['quantiles'], dtype=float)
        return float(np.interp(raw, q, np.linspace(0.0, 1.0, len(q))))
    if calib and 'mu' in calib:
        z = (raw - calib['mu']) / max(calib.get('sigma', 1.0), 1e-9)
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return 0.5


def _cap_eff_quantile(raw, quantiles, cap_base, window, rho=0.5):
    """raw → probe ECDF 백분위 p → cap = cap_base·(1 + ρ·(2p−1)).
       p ~ Uniform[0,1] 이라 E[2p−1]=0 → 평균이 정확히 cap_base (ρ 무관, clamp 불필요).
       반환 (cap_eff, g=2p−1)."""
    import numpy as np
    q = np.asarray(quantiles, dtype=float)
    pgrid = np.linspace(0.0, 1.0, len(q))
    p = float(np.interp(raw, q, pgrid))                 # raw → 백분위 [0,1]
    g = 2.0 * p - 1.0                                   # [-1,1]
    cap = int(round(cap_base * (1.0 + rho * g)))
    return max(window + 2, cap), g


def _divisors_in_range(B, lo, hi):
    """B 의 약수 중 [lo, hi] 범위 (예산 정확히 채우려면 chunk 가 B 를 나눠야 함)."""
    ds = [d for d in range(max(1, int(lo)), int(hi) + 1) if B % d == 0]
    return ds or [max(1, min(int(hi), B))]


def _chunk_eff_from_signal(raw, calib, B, chunk_min=4, chunk_max=28, gamma=1.0):
    """분산도 raw → 백분위 p → chunk 크기. 집중(p↓, QA span)→큰 chunk, 분산(p↑, few-shot)→작은 chunk.
       gamma: 매핑 sharpness. γ>1 → 분산일수록 chunk_min(=1)로 더 공격적으로 떨어짐(다이나믹↑).
              γ=1 선형, γ<1 큰 chunk 쪽으로. B 의 약수로 snap(예산 정확). 반환 (chunk_eff, p)."""
    p = _bf_percentile(raw, calib)
    g = (1.0 - p) ** max(gamma, 1e-6)                     # g: 1(집중)~0(분산), γ>1 면 0 쪽으로 당김
    c = chunk_min + g * (chunk_max - chunk_min)
    cand = _divisors_in_range(B, chunk_min, chunk_max)
    c_snap = min(cand, key=lambda d: abs(d - c))
    return int(c_snap), p


def _cap_eff_from_signal(raw, mu, sigma, cap_base, window, rho=0.5, tau=1.0):
    """(fallback) z-score → tanh → cap_eff. 평균은 근사 보존(왜도 시 드리프트). 반환 (cap_eff, g)."""
    z   = (raw - mu) / max(sigma, 1e-9)
    g   = math.tanh(z / max(tau, 1e-9))                 # (-1,1)
    cap = cap_base * (1.0 + rho * g)
    lo  = max(window + 2, int(round(cap_base * (1.0 - rho))))
    hi  = int(round(cap_base * (1.0 + rho)))
    cap = int(round(cap))
    return max(lo, min(cap, hi)), g


# probe 누적: dataset → {stat: [values]} (per-dataset 평균으로 변별력 확인)
_BF_PROBE_ACC = {}


def _bf_probe_accumulate(dataset, stats, beta):
    """probe: dataset별 통계/beta 를 누적하고 running 평균을 출력 + wandb 로그 (calibration 진단)."""
    acc = _BF_PROBE_ACC.setdefault(dataset, {})
    for k, v in stats.items():
        acc.setdefault(k, []).append(v)
    acc.setdefault('beta_final', []).append(beta)
    n = len(acc['beta_final'])
    running = {k: (sum(vs) / len(vs)) for k, vs in acc.items()}            # per-dataset running 평균
    means = " ".join(f"{k}={v:.3f}" for k, v in running.items())
    print(f"[BF-probe] ds={dataset} n={n} | {means}")
    # wandb 로그: bf_probe/<dataset>/<stat> (summary=최종 평균, log=running 시계열)
    try:
        import wandb
        if getattr(wandb, 'run', None) is not None:
            payload = {f"bf_probe/{dataset}/{k}": v for k, v in running.items()}
            payload[f"bf_probe/{dataset}/n"] = float(n)
            for kk, vv in payload.items():
                wandb.run.summary[kk] = vv                                 # 최종 per-dataset 평균(스칼라)
            wandb.log(payload)                                            # running 평균 시계열
    except Exception:
        pass


# adaptive 누적: dataset → {field: [values]} (cap_eff/g/raw/beta_final per-dataset 평균)
_BF_ADAPT_ACC = {}
_BF_ADAPT_GLOBAL = {'cap_eff': [], 'g': []}   # 전역(모든 dataset) 누적 → 평균 보존 검증
_BF_CHUNK_ACC = {}                            # adaptive chunk: dataset → {field: [values]}
_BF_CHUNK_GLOBAL = []                          # 전역(모든 dataset) chunk_eff → 평균


def _bf_chunk_accumulate(dataset, stat_key, raw, p, chunk_eff):
    """adaptive chunk: dataset별 chunk_eff/percentile/분산도 running 평균 + 전역 평균 출력 + wandb 로그."""
    acc = _BF_CHUNK_ACC.setdefault(dataset, {})
    for k, v in [(stat_key, raw), ('p', p), ('chunk_eff', float(chunk_eff))]:
        acc.setdefault(k, []).append(v)
    n = len(acc['chunk_eff'])
    running = {k: (sum(vs) / len(vs)) for k, vs in acc.items()}
    _BF_CHUNK_GLOBAL.append(float(chunk_eff))
    gmean = sum(_BF_CHUNK_GLOBAL) / len(_BF_CHUNK_GLOBAL)
    means = " ".join(f"{k}={v:.3f}" for k, v in running.items())
    print(f"[chunk-adapt-avg] ds={dataset} n={n} | {means} | GLOBAL chunk_eff_mean={gmean:.2f}")
    try:
        import wandb
        if getattr(wandb, 'run', None) is not None:
            payload = {f"bf_chunk/{dataset}/{k}": v for k, v in running.items()}
            payload[f"bf_chunk/{dataset}/n"] = float(n)
            payload["bf_chunk/_global/chunk_eff_mean"] = gmean
            for kk, vv in payload.items():
                wandb.run.summary[kk] = vv
            wandb.log(payload)
    except Exception:
        pass


def bf_log_summary_table(dataset_scores=None, cap_base=None):
    """run 종료 시 요약. (bf_adapt/* wandb 로깅은 비활성 — cap_eff 경로 미사용. no-op 유지)"""
    return


def _bf_adapt_accumulate(dataset, stat_key, raw, z, g, cap_eff, beta_final):
    """adaptive: dataset별 cap_eff/g/통계 running 평균 + 전역 평균(평균 보존 검증) 출력 + wandb 로그."""
    acc = _BF_ADAPT_ACC.setdefault(dataset, {})
    for k, v in [(stat_key, raw), ('z', z), ('g', g),
                 ('cap_eff', float(cap_eff)), ('beta_final', float(beta_final))]:
        acc.setdefault(k, []).append(v)
    n = len(acc['cap_eff'])
    running = {k: (sum(vs) / len(vs)) for k, vs in acc.items()}
    # 전역(모든 dataset) 누적 → cap_eff 전역 평균 = cap_base 인지 확인 (평균 보존)
    _BF_ADAPT_GLOBAL['cap_eff'].append(float(cap_eff))
    _BF_ADAPT_GLOBAL['g'].append(float(g))
    gmean = sum(_BF_ADAPT_GLOBAL['cap_eff']) / len(_BF_ADAPT_GLOBAL['cap_eff'])
    gN    = len(_BF_ADAPT_GLOBAL['cap_eff'])
    means = " ".join(f"{k}={v:.3f}" for k, v in running.items())
    print(f"[BF-adapt-avg] ds={dataset} n={n} | {means} | GLOBAL cap_eff_mean={gmean:.2f} (N={gN})")
    # (bf_adapt/* wandb 로깅은 제거 — cap_eff 경로 비활성 중. 콘솔 print 만 유지)


def select_KV_lookahead_stage(full_past_kv, config):

    # Stage 1 backbone = first_method (미지정 시 lookahead_method 로 폴백)
    method = getattr(config, 'first_method', None) or config.lookahead_method
    max_capacity_prompts = config.lookahead_max_capacity_prompts
    kernel_sizes = 7
    pooling = "maxpool"
    window_sizes = config.window_sizes
    if method.lower() in ["streamingllm"]:
        window_sizes = max_capacity_prompts - 4

    if method.lower() == 'fullkv':
        return full_past_kv

    # adaptive_pyramidkv (Stage-1): pyramid budget 으로 동작(concentration adaptive 미사용).
    #   - budget 의 base B 를 stage2_window 기준(B = max_cap - stage2_window)으로 계산.
    #     → Stage-2 가 그대로 재사용 시 budget + stage2_window = max_cap 로 정확히 채워짐.
    #   - Stage-1 자체 압축은 local window(window_sizes) 스코어링 + recent window 유지(임시 캐시).
    #   - per-layer budget 을 config 에 저장 → Stage-2 가 재사용 (새 budget 구성 X)
    if method.lower() == 'adaptive_pyramidkv':
        beta     = getattr(config, 'first_beta', None) or 20
        bmode    = getattr(config, 'budget_mode', 'pyramid')       # 'pyramid' | 'adaptive'
        gamma    = getattr(config, 'adaptive_gamma', 1.0)
        head_agg = getattr(config, 'head_agg', 'perhead')
        n_rep    = max(1, getattr(config, 'num_attention_heads', 1) // max(1, getattr(config, 'num_key_value_heads', 1)))
        stage2_w = getattr(config, 'stage2_window_sizes', window_sizes)
        B = max_capacity_prompts - stage2_w                        # ← stage2_window 기준 (예: 64-8=56)
        N = len(full_past_kv)
        # pass 1: 레이어별 pooled(+demand) 수집
        clusters, pooled_list, demands, caps = [], [], [], []
        for layer_idx in range(N):
            cl = AdaptivePyramidKVCluster(
                num_hidden_layers = config.num_hidden_layers, window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts, kernel_size = kernel_sizes,
                pooling = pooling, merge = None, layer_idx = layer_idx, beta = beta,
                head_agg = head_agg, num_key_value_groups = n_rep)
            pooled, demand = cl.score(full_past_kv.key_cache[layer_idx],
                                      full_past_kv.temp_local_window_query[layer_idx], laq=False)
            clusters.append(cl); pooled_list.append(pooled); demands.append(demand); caps.append(pooled.shape[-1])
        # budget 결정
        pyr = [_pyramid_layer_budget(B, beta, l, N) for l in range(N)]   # 항상 계산 (blend·로깅용)
        if bmode == 'adaptive':
            b_min = max(1, int(B // max(beta, 1)))
            b_max = max(b_min, int(2 * B - B // max(beta, 1)))
            adp = _allocate_budgets(demands, B * N, caps, gamma=gamma, min_keep=b_min, max_per_layer=b_max)
            lam = float(getattr(config, 'budget_mix', 1.0))         # λ: 1=순수 adaptive, 0=순수 pyramid
            if lam >= 1.0:
                budgets = adp
            elif lam <= 0.0:
                budgets = pyr
            else:                                                   # 혼합: λ·adaptive + (1−λ)·pyramid (총합 보존)
                mixed   = [lam * adp[i] + (1.0 - lam) * pyr[i] for i in range(N)]
                budgets = _conserve_round(mixed, B * N, caps, floor=b_min)
            # (C) per-layer budget 로깅: pyramid vs adaptive vs final 비교
            print(f"[adaptive_pyramidkv s1] mode=adaptive B={B} mix={lam} mean={sum(budgets)//N} "
                  f"total={sum(budgets)} ideal(N*B)={B*N} +window→Σcache={sum(budgets)+N*stage2_w} "
                  f"snapkv(N*max_cap)={N*max_capacity_prompts}")
            print(f"   pyramid : {pyr}")
            print(f"   adaptive: {adp}")
            print(f"   final   : {budgets}")
        else:                                                       # 'pyramid': 고정 pyramid (beta=기울기)
            budgets = pyr
            print(f"[adaptive_pyramidkv s1] mode=pyramid B={B} mean={sum(budgets)//N} "
                  f"total={sum(budgets)} ideal(N*B)={B*N} +window→Σcache={sum(budgets)+N*stage2_w} "
                  f"snapkv(N*max_cap)={N*max_capacity_prompts} per-layer={budgets}")
        config._adaptive_pyramid_budgets = budgets                  # Stage-2 재사용용 저장
        # pass 2: 할당 budget 으로 압축
        stage1_decode_kv = DynamicCache_LAQ()
        used = []
        for layer_idx in range(N):
            budget = max(1, min(budgets[layer_idx], pooled_list[layer_idx].shape[-1]))
            k_c, v_c = clusters[layer_idx].compress(full_past_kv.key_cache[layer_idx],
                                                    full_past_kv.value_cache[layer_idx], pooled_list[layer_idx], budget)
            used.append(budget)
            stage1_decode_kv.update(full_past_kv.temp_local_window_query[layer_idx], k_c, v_c, layer_idx, 16)
        if used != list(budgets):                                   # num_context clamp 로 실제 적용값이 다르면 표시
            print(f"   applied : {used}  (num_context clamp 반영)")
        return stage1_decode_kv

    stage1_decode_kv = DynamicCache_LAQ()
    cum_vote = None                                                    # cross-layer voting 누적
    for layer_idx in range(len(full_past_kv)):
        if method.lower() == 'pyramidkv':
            cluster = PyramidKVCluster(
                num_hidden_layers = config.num_hidden_layers,
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                layer_idx = layer_idx,
                beta = getattr(config, 'first_beta', None) or 20,
                xlayer_alpha = getattr(config, 'xlayer_vote_alpha', 0.0),
            )
        elif method.lower() == 'snapkv':
            cluster = SnapKVCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                layer_idx = layer_idx,
            )
        elif method.lower() == 'streamingllm':
            cluster = StreamingLLMKVCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
            )
        elif method.lower() == 'h2o':
            cluster = H2OKVCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
            )
        else:
            raise ValueError(f"Unsupported first_method: {method}")

        # Stage 1 은 local window 스코어링(update_kv) — lookahead 생성을 위한 임시 압축
        cluster.cum_vote = cum_vote                                    # 하위 누적 vote 주입 (PyramidKVCluster)
        key_states_compress, value_states_compress = cluster.update_kv(full_past_kv.key_cache[layer_idx],
                                                                       full_past_kv.temp_local_window_query[layer_idx],
                                                                       full_past_kv.value_cache[layer_idx], None, None)
        lv = getattr(cluster, 'last_vote', None)                       # 이 레이어 vote 를 깊이로 누적
        if lv is not None:
            cum_vote = lv if cum_vote is None else cum_vote + lv
        stage1_decode_kv.update(full_past_kv.temp_local_window_query[layer_idx], key_states_compress, value_states_compress, layer_idx, 16)
        try:                                              # baseline Stage-1(lookahead pool) 예산·압축률 로깅
            from pyramidkv.kv_cache_tree import _log_budget
            _log_budget(getattr(config, '_cur_dataset', '?'),
                        key_states_compress.shape[-2] - window_sizes, window_sizes,
                        do_log=(layer_idx == 0), prefix='budget_s1',
                        full_len=full_past_kv.key_cache[layer_idx].shape[-2])
        except Exception:
            pass

    return stage1_decode_kv


def select_KV_lookahead_tree_stage(full_past_kv, config):

    method = config.lookahead_method
    max_capacity_prompts = config.lookahead_max_capacity_prompts
    kernel_sizes = 7
    pooling = "maxpool"
    window_sizes = config.window_sizes
    if method.lower() in ["snapkv","pyramidkv","h2o","cam", "l2norm", "adakv", "headkv", "think", "graphkv", "adaptivechunkkv"]:
        window_sizes = window_sizes
    elif method.lower() in ["streamingllm"]:
        window_sizes = max_capacity_prompts - 4
    
    stage1_decode_kv = DynamicCache_LAQ_Tree()
    cum_vote = None                                                    # cross-layer voting 누적
    votes_list = []                                                    # 레이어별 vote (xlayer 불일치 통계용)
    indices  = None                                                    # 마지막 레이어 선택 인덱스 (return 용)
    for layer_idx in range(len(full_past_kv)):
        if method.lower() == 'fullkv':
            return full_past_kv

        # adaptivechunkkv: per-kv-group seedgrow Stage-1 (독립 경로, early continue)
        if method.lower() == 'adaptivechunkkv':
            G = (getattr(config, 'num_attention_heads', 24) //
                 max(1, getattr(config, 'num_key_value_heads', 8)))
            cluster = AdaptiveChunkKVCluster(
                window_size          = window_sizes,
                max_capacity_prompt  = max_capacity_prompts,
                layer_idx            = layer_idx,
                num_hidden_layers    = config.num_hidden_layers,
                kernel_size          = kernel_sizes,
                pooling              = pooling,
                grow_tau             = getattr(config, 'grow_tau', 0.3),
                grow_max_width       = getattr(config, 'grow_max_width', 8),
                grow_floor_mult      = getattr(config, 'grow_floor_mult', 1.0),
                lookahead_size       = getattr(config, 'lookahead_size', 8),
                beta                 = getattr(config, 'pyramid_beta', 20),
                beta_final           = getattr(config, 'pyramid_beta_final', 1),
                num_key_value_groups = G,
                seedgrow_perhead     = getattr(config, 'seedgrow_perhead', False),
                sg_agg               = getattr(config, 'sg_agg', 'max'),
                sg_auto_share        = getattr(config, 'sg_auto_share', False),
                sg_div_thresh        = getattr(config, 'sg_div_thresh', 0.35),
                sg_probe_b           = getattr(config, 'sg_probe_b', 64),
            )
            cluster.cur_dataset = getattr(config, '_cur_dataset', '?')       # Stage-1 예산 wandb 로그용
            cluster.sg_adaptive_budget = getattr(config, 'sg_adaptive_budget', False)  # Stage-2 B_eff 계산·전달
            cluster.sg_cover_rho       = getattr(config, 'sg_cover_rho', 0.9)
            key_states_compress, value_states_compress = cluster.update_kv(
                full_past_kv.key_cache[layer_idx],
                full_past_kv.temp_local_window_query[layer_idx],
                full_past_kv.value_cache[layer_idx], None, G)
            stage1_decode_kv.update(full_past_kv.temp_local_window_query[layer_idx],
                                    key_states_compress, value_states_compress, layer_idx, 16)
            indices = cluster.get_indices()
            continue

        if method.lower() == 'snapkv':
            methodCluster = SnapKVCluster
        if method.lower() == 'pyramidkv':
            methodCluster = PyramidKVCluster
        if method.lower() == 'streamingllm':
            methodCluster = StreamingLLMKVCluster
        if method.lower() == 'h2o':
            methodCluster = H2OKVCluster

        if method.lower() == 'snapkv':
            cluster = methodCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                layer_idx = layer_idx,
            )
        elif method.lower() == 'pyramidkv':
            cluster = methodCluster(
                num_hidden_layers = config.num_hidden_layers,
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                layer_idx = layer_idx,
                beta = getattr(config, 'pyramid_beta', 20),
                lookahead_size = config.lookahead_size,
                xlayer_alpha = getattr(config, 'xlayer_vote_alpha', 0.0),
            )
        else:
            cluster = methodCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
            )

        cluster.cum_vote = cum_vote                                    # 하위 누적 vote 주입 (PyramidKVCluster)
        key_states_compress, value_states_compress = cluster.update_kv(full_past_kv.key_cache[layer_idx],
                                                                        full_past_kv.temp_local_window_query[layer_idx],
                                                                        full_past_kv.value_cache[layer_idx], None, None)
        lv = getattr(cluster, 'last_vote', None)                       # 이 레이어 vote 깊이 누적
        if lv is not None:
            cum_vote = lv if cum_vote is None else cum_vote + lv
            votes_list.append(lv.detach())                             # 레이어별 vote 보관 (xlayer 통계)
        stage1_decode_kv.update(full_past_kv.temp_local_window_query[layer_idx], key_states_compress, value_states_compress, layer_idx, 16)
        # print(stage1_decode_kv.temp_local_window_query[layer_idx].shape)
        # input()

        indices = cluster.get_indices()

    # ── Stage-1 consensus → Consensus-Adaptive KV Budget (per-input, 평균 보존) ──
    #   probe: 통계만 로그 + 전역 μ,σ 를 calib json 에 저장.
    #   adaptive: calib μ,σ 로 z-score → cap_eff(총 budget, 주 레버) + beta_final(보조).
    do_adapt = getattr(config, 'adaptive_beta_final', False)
    do_probe = getattr(config, 'beta_final_probe', False)
    do_chunk = getattr(config, 'adaptive_chunk', False)
    config._cap_eff = None
    config._beta_final_est = None
    config._retrieval_chunk_eff = None
    if (do_adapt or do_probe or do_chunk) and method.lower() == 'pyramidkv':
        stat_key   = getattr(config, 'beta_final_stat', 'coverage')
        win2       = getattr(config, 'stage2_window_sizes', window_sizes)   # 최종 캐시 window
        B1         = max(1, max_capacity_prompts - window_sizes)            # Stage-1 budget (정규화용)
        cap_base   = max_capacity_prompts
        calib_path = getattr(config, '_bf_calib_path', 'bf_calib.json')
        ds         = getattr(config, '_cur_dataset', '?')
        stats      = _beta_final_stats(cum_vote, B1, votes_list)
        raw        = stats.get(stat_key)
        _cvn = 'None' if cum_vote is None else tuple(cum_vote.shape)
        print(f"[BF-est] ds={ds} method={method} probe={do_probe} cum_vote={_cvn} "
              f"n_votes={len(votes_list)} {stat_key}={'NA' if raw is None else round(raw,4)}")

        if do_probe:
            if raw is not None:
                _bf_update_global(stat_key, raw)            # 전역 분포 누적(Welford)
                _bf_write_calib(calib_path, stat_key)       # μ,σ 저장 (본실행이 로드)
            _bf_probe_accumulate(ds, stats, float('nan'))   # per-dataset 평균 로그 + wandb
        elif do_adapt and raw is not None:
            calib  = _bf_load_calib(calib_path, stat_key)
            bf_map = getattr(config, 'bf_map', 'quantile')
            rho    = float(getattr(config, 'bf_rho', 0.5))
            cap_eff = None; gsig = 0.0; zval = 0.0
            if bf_map == 'quantile' and calib and 'quantiles' in calib:
                # 정확한 평균 보존: raw → ECDF 백분위 → cap (E[cap]=cap_base, ρ 무관)
                cap_eff, gsig = _cap_eff_quantile(raw, calib['quantiles'], cap_base, win2, rho)
            else:
                # fallback: z-score tanh (평균 근사 보존)
                mu = (calib['mu'] if calib else None) or getattr(config, 'bf_mu', None)
                sigma = (calib['sigma'] if calib else None) or getattr(config, 'bf_sigma', None)
                if mu is not None and sigma is not None:
                    tau = float(getattr(config, 'bf_tau', 1.0))
                    cap_eff, gsig = _cap_eff_from_signal(raw, mu, sigma, cap_base, win2, rho, tau)
                    zval = (raw - mu) / max(sigma, 1e-9)
            if cap_eff is None:
                print(f"[BF-adapt] calib 없음(probe 먼저 실행) → cap/beta 미변경 (cap={cap_base})")
            else:
                config._cap_eff = cap_eff                   # 주 레버: 총 budget (평균 보존)
                # 보조: beta_final 도 같은 g 로 (분산↑→가파름).
                bmax = float(getattr(config, 'pyramid_beta_final', 9))
                bmid = float(getattr(config, 'beta_final_min', 1.0))
                config._beta_final_est = float(min(max(bmid * (1.0 + max(gsig, 0.0) * (bmax / max(bmid,1) - 1.0)), 1.0), bmax))
                print(f"[BF-adapt] ds={ds} map={bf_map} {stat_key}={raw:.4f} g={gsig:+.2f} "
                      f"→ cap_eff={cap_eff} (base {cap_base}, ρ={rho}) beta_final={config._beta_final_est:.2f}")
                _bf_adapt_accumulate(ds, stat_key, raw, zval, gsig, cap_eff, config._beta_final_est)

        # ── adaptive chunk size (retrieval): 집중→큰 chunk(span 보존), 분산→작은 chunk(coverage) ──
        if do_chunk and (not do_probe) and raw is not None:
            calib   = _bf_load_calib(calib_path, stat_key)
            B_ret   = max(1, max_capacity_prompts - win2)               # 최종 캐시 budget (chunk 가 나눌 대상)
            c_lo    = int(getattr(config, 'chunk_min', 4))
            c_hi    = int(getattr(config, 'chunk_max', 28))
            c_gam   = float(getattr(config, 'chunk_gamma', 1.0))
            chunk_eff, p = _chunk_eff_from_signal(raw, calib, B_ret, c_lo, c_hi, c_gam)
            config._retrieval_chunk_eff = chunk_eff
            print(f"[chunk-adapt] ds={ds} {stat_key}={raw:.4f} p={p:.2f} γ={c_gam} "
                  f"→ chunk_eff={chunk_eff} (B={B_ret}, range {c_lo}~{c_hi}; 집중→크게/분산→작게)")
            _bf_chunk_accumulate(ds, stat_key, raw, p, chunk_eff)

    # ── adaptive chunk size (Stage-1 spread → Stage-2 grow_max_width) ──────────
    # adaptivechunkkv Stage-1에서만 의미: per-kv-group 선택의 union spread로 입력 분포 감지.
    #   spread_ratio = |union(kv-group 위치)| / min(kvh·B, context_len)
    #   high spread (trec: demo 분산) → W=1  (Stage-2 diverse 위치 극대화)
    #   low  spread (QA: span 집중)  → W_max (Stage-2 블록 확장으로 span 포착)
    #   공식: adaptive_W = max(1, round(W_max × (1 − spread_ratio)))
    config._adaptive_grow_max_width = None                             # reset (non-adaptivechunkkv 경우 None)
    if method.lower() == 'adaptivechunkkv' and indices is not None:
        import numpy as _np
        _bsz, _qh, _B = indices.shape
        _G   = max(1, getattr(config, 'num_attention_heads', _qh) //
                       max(1, getattr(config, 'num_key_value_heads', _qh)))
        _kvh = max(1, _qh // _G)
        _ctx = max(1, full_past_kv.key_cache[0].shape[2] - window_sizes)

        _idx = indices[0].detach().cpu().numpy()                       # [qh, B]
        _union = set()
        for _k in range(_kvh):
            _union.update(_idx[_k * _G].tolist())                      # 그룹 대표 q-head
        _actual      = len(_union)
        _max_possible = min(_kvh * _B, _ctx)
        spread_ratio  = _actual / max(_max_possible, 1)

        _W_max      = int(getattr(config, 'grow_max_width', 8))
        adaptive_W  = max(1, round(_W_max * (1.0 - spread_ratio)))
        config._adaptive_grow_max_width = adaptive_W
        config._stage1_spread_ratio     = float(spread_ratio)
        print(f"[adaptive-W] spread={spread_ratio:.3f} "
              f"union={_actual}/{_max_possible} W_max={_W_max} → W={adaptive_W}")

    return stage1_decode_kv, indices


def select_KV_decoding_stage(full_past_kv, new_kv, lookahead_size, method, max_capacity_prompts, all_query, stage2_window_sizes, config=None):
    # Stage 2 method = second_method (config 우선 → 인자 method → snapkv)
    second_method = (getattr(config, 'second_method', None) if config is not None else None) or method or 'snapkv'
    method = second_method
    kernel_sizes = 7
    pooling = "maxpool"
    if method.lower() in ["streamingllm"]:
        window_sizes = max_capacity_prompts - 4
    else:
        window_sizes = stage2_window_sizes

    if method.lower() == 'fullkv':
        return full_past_kv

    num_hidden_layers = len(full_past_kv)
    beta = ((getattr(config, 'second_beta', None) or 20)
            if config is not None else 20)

    # adaptive_pyramidkv (Stage-2): Stage-1 의 pyramid budget(레이어별 개수)을 재사용,
    #   토큰은 lookahead 윈도우 스코어로 재선택 (새 budget 구성 X).
    if method.lower() == 'adaptive_pyramidkv':
        stored = getattr(config, '_adaptive_pyramid_budgets', None) if config is not None else None
        B = max_capacity_prompts - window_sizes
        stage2_decode_kv = DynamicCache()
        used = []
        for layer_idx in range(num_hidden_layers):
            cluster = AdaptivePyramidKVCluster(
                num_hidden_layers = num_hidden_layers, window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts, kernel_size = kernel_sizes,
                pooling = pooling, merge = None, layer_idx = layer_idx, beta = beta,
                lookahead_size = lookahead_size,
                head_agg = (getattr(config, 'head_agg', 'perhead') if config is not None else 'perhead'),
                num_key_value_groups = max(1, getattr(config, 'num_attention_heads', 1) // max(1, getattr(config, 'num_key_value_heads', 1))) if config is not None else 1)
            pooled, _ = cluster.score(full_past_kv.key_cache[layer_idx],
                                      new_kv.temp_local_window_query[layer_idx], laq=True)
            if stored is not None and layer_idx < len(stored):
                budget = stored[layer_idx]                    # Stage-1 pyramid budget 재사용
            else:                                             # 폴백: Stage-2 자체 pyramid budget
                mn = max(1, int(B // max(beta, 1)))
                mx = max(mn, int(2 * B - B // max(beta, 1)))
                steps = (mx - mn) // max(num_hidden_layers - 1, 1)
                budget = int(mx - layer_idx * steps)
            budget = max(1, min(int(budget), pooled.shape[-1]))
            k_c, v_c = cluster.compress(full_past_kv.key_cache[layer_idx], full_past_kv.value_cache[layer_idx], pooled, budget)
            used.append(budget)
            stage2_decode_kv.update(k_c, v_c, layer_idx)
        print(f"adaptive_pyramidkv(stage2, reuse stage1 budget + lookahead select) "
              f"budget(min/max/mean)={min(used)}/{max(used)}/{sum(used)//len(used)} "
              f"reused={'yes' if stored is not None else 'no(fallback)'}")
        return stage2_decode_kv

    stage2_decode_kv = DynamicCache()
    cum_vote = None                                                    # cross-layer voting 누적
    for layer_idx in range(len(full_past_kv)):
        if method.lower() == 'pyramidkv':
            cluster = PyramidKVCluster(
                num_hidden_layers = num_hidden_layers,
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                layer_idx = layer_idx,
                beta = beta,
                lookahead_size = lookahead_size,
                xlayer_alpha = (getattr(config, 'xlayer_vote_alpha', 0.0) if config is not None else 0.0),
            )
        elif method.lower() == 'snapkv':
            cluster = SnapKVCluster(
                window_size = window_sizes,
                max_capacity_prompt = max_capacity_prompts,
                kernel_size = kernel_sizes,
                pooling = pooling,
                merge = None,
                lookahead_size = lookahead_size,
            )
        else:
            raise ValueError(f"Unsupported second_method: {method} "
                             f"(update_kv_LAQ 를 가진 snapkv/pyramidkv/adaptive_pyramidkv 만 지원)")

        # Stage 2 는 lookahead 윈도우 스코어링(update_kv_LAQ)
        cluster.cum_vote = cum_vote                                    # 하위 누적 vote 주입 (PyramidKVCluster)
        key_states_compress, value_states_compress = cluster.update_kv_LAQ(full_past_kv.key_cache[layer_idx],
                                                                           new_kv.temp_local_window_query[layer_idx],
                                                                           full_past_kv.value_cache[layer_idx], None, None)
        lv = getattr(cluster, 'last_vote', None)                       # 이 레이어 vote 깊이 누적
        if lv is not None:
            cum_vote = lv if cum_vote is None else cum_vote + lv
        stage2_decode_kv.update(key_states_compress, value_states_compress, layer_idx)
        try:                                              # baseline Stage-2(decode) 예산·압축률 로깅
            from pyramidkv.kv_cache_tree import _log_budget
            _log_budget(getattr(config, '_cur_dataset', '?'),
                        key_states_compress.shape[-2] - window_sizes, window_sizes,
                        do_log=(layer_idx == 0),
                        full_len=full_past_kv.key_cache[layer_idx].shape[-2])
        except Exception:
            pass

    return stage2_decode_kv
        


def LlamaForCausalLM_forward_LAQ(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, CausalLMOutputWithPast]:
    r"""
    Args:
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

    Returns:

    Example:

    ```python
    >>> from transformers import AutoTokenizer, LlamaForCausalLM

    >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
    >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    >>> prompt = "Hey, are you conscious? Can you talk to me?"
    >>> inputs = tokenizer(prompt, return_tensors="pt")

    >>> # Generate
    >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
    >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
    ```"""
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
    def calc_logits(self, input_ids, attention_mask, position_ids, past_key_values, cache_position):

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        # 마지막 위치 logits 만 쓰므로 lm_head 를 그 한 토큰에만 적용한다.
        # 전체 시퀀스에 투영하면 [1, L, 128256] 임시 텐서(긴 프롬프트에서 10 GB+)가 잡혔다가
        # 곧바로 버려져, 학습 잡과 GPU 를 공유할 때 OOM 의 원인이 된다. 결과는 동일.
        hidden_states = outputs[0][:, -1:, :]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()
        return outputs, logits

    kv_len = past_key_values.get_seq_length()


    '''
    🎨 전체 흐름 시각화 (Prefill Stage: if kv_len == 0:)
    처음 긴 프롬프트가 들어왔을 때, 코드는 내부적으로 5단계의 마법을 부립니다.
    '''
    if kv_len == 0: 

        '''
        1단계: 원본 프롬프트 전체 계산 (full_past_kv)
        먼저 들어온 긴 프롬프트를 온전히 다 읽고 전체 KV 캐시를 만듭니다
        '''
        past_key_values = DynamicCache_LAQ()
        outputs, logits = calc_logits(self, input_ids=input_ids, 
                                      attention_mask=attention_mask, 
                                      position_ids=position_ids, 
                                      past_key_values=past_key_values, 
                                      cache_position=cache_position)
        
        ori_logits = logits
        full_past_kv = outputs.past_key_values
        id0 = get_softmax_max_tokenid(logits, self.config.tokenizer)
        new_token = [id0]

        '''
        2단계: 1차 임시 압축 (stage1_decode_kv)
        미래의 단어를 빠르게 미리 만들어보기 위해, 무거운 전체 캐시를 잠시 가볍게 1차 압축합니다.
        '''
        stage1_decode_kv = select_KV_lookahead_stage(full_past_kv, self.config)
        past_key_values = stage1_decode_kv

        '''
        3단계: 🔮 미래 토큰 미리보기 (Lookahead Generation Loop)
        일반적인 forward 함수에는 절대 없는 while 루프가 등장합니다. 
        모델 스스로 앞으로 나올 단어들을 lookahead_size 만큼 미리 추론해 봅니다.
        '''
        while len(new_token) <= self.config.lookahead_size:

            input_ids = torch.tensor([[new_token[-1]]], dtype=torch.long, device='cuda:0')
            attention_mask = torch.cat((attention_mask, torch.tensor([[1]], dtype=torch.long, device='cuda:0')), dim=1)
            position_ids = torch.tensor([[position_ids[0][-1]+1]], dtype=torch.long, device='cuda:0')
            cache_position = torch.tensor([cache_position[-1]+1], dtype=torch.long, device='cuda:0')
            outputs, logits = calc_logits(self, input_ids=input_ids, 
                                          attention_mask=attention_mask, 
                                          position_ids=position_ids, 
                                          past_key_values=past_key_values, 
                                          cache_position=cache_position)
            
            new_id = get_softmax_max_tokenid(logits, self.config.tokenizer)
            past_key_values = outputs.past_key_values
            if new_id == self.config.tokenizer.eos_token_id or len(new_token) == self.config.lookahead_size:
                break
            new_token.append(new_id)

        '''
        4단계: 2차 최종 압축 (Stage 2 Decoding KV)
        이제 미리 만들어본 미래의 Query들을 바탕으로, 
        아까 1단계에서 저장해둔 원본 full_past_kv 중 진짜 중요한 정보가 무엇인지 정확하게 채점하여 최종 압축을 수행합니다.
        '''
        outputs.past_key_values = select_KV_decoding_stage(full_past_kv,
                                                           past_key_values, len(new_token),
                                                           self.config.lookahead_method,
                                                           self.config.max_capacity_prompts,
                                                           self.config.all_query,
                                                           self.config.stage2_window_sizes,
                                                           self.config)
        
        '''
        5단계: 원래 상태로 복구 및 반환
        내부적으로 미래를 훔쳐보는 작업을 끝냈으니, 
        마치 아무 일도 없었던 것처럼 제일 처음 계산했던 프롬프트의 결과(ori_logits)를 반환합니다. 
        단, 메모리(KV Cache)는 완벽하게 압축된 상태입니다.
        '''
        logits = ori_logits
        full_past_kv = None
        past_key_values = None
        torch.cuda.empty_cache()       
    else:
        outputs, logits = calc_logits(self, input_ids=input_ids, 
                                      attention_mask=attention_mask, 
                                      position_ids=position_ids, 
                                      past_key_values=past_key_values, 
                                      cache_position=cache_position)
        
    '''
    기존 SnapKV 방식은 "정답은" 이라는 프롬프트의 맨 마지막 단어의 시선(Query)만으로 과거를 평가했습니다.
    하지만 "정답은" 이라는 단어 자체는 뜻이 없기 때문에, 정작 중요한 "수도"나 "대한민국"이라는 토큰을 실수로 지워버릴(Eviction) 위험이 큽니다.

    하지만 LAQ 코드의 while 루프를 통해 모델이 스스로 "서울" 이라는 단어를 미리 떠올려 본다면 어떨까요?
    "서울"이라는 단어는 당연히 "대한민국", "수도"라는 과거 토큰과 아주 강력한 연관성(Attention)을 가지게 됩니다. 
    따라서 미래의 단어를 조금만 미리 생성해 보고 그 시선(Lookahead Query)을 사용하면, 절대로 중요한 정보를 실수로 지우지 않게 됩니다. 
    결과적으로, else: 구문으로 빠지는 Decoding 단계에서는 엄청나게 가벼우면서도 핵심 정보가 100% 보존된 캐시를 사용하여 빠르고 정확하게 텍스트를 생성할 수 있게 됩니다.
    '''

    loss = None
    if labels is not None:
        raise ValueError('Not implemented')
        # # Shift so that tokens < n predict n
        # shift_logits = logits[..., :-1, :].contiguous()
        # shift_labels = labels[..., 1:].contiguous()
        # # Flatten the tokens
        # loss_fct = CrossEntropyLoss()
        # shift_logits = shift_logits.view(-1, self.config.vocab_size)
        # shift_labels = shift_labels.view(-1)
        # # Enable model parallelism
        # shift_labels = shift_labels.to(shift_logits.device)
        # loss = loss_fct(shift_logits, shift_labels)

    if not return_dict:
        raise ValueError('Not implemented')

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )


def LlamaForCausalLM_forward_LAQ_Tree(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, CausalLMOutputWithPast]:
    r"""
    Args:
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

    Returns:

    Example:

    ```python
    >>> from transformers import AutoTokenizer, LlamaForCausalLM

    >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
    >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    >>> prompt = "Hey, are you conscious? Can you talk to me?"
    >>> inputs = tokenizer(prompt, return_tensors="pt")

    >>> # Generate
    >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
    >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
    ```"""
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
    def calc_logits(self, input_ids, attention_mask, position_ids, past_key_values, cache_position):

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        # 마지막 위치 logits 만 쓰므로 lm_head 를 그 한 토큰에만 적용한다.
        # 전체 시퀀스에 투영하면 [1, L, 128256] 임시 텐서(긴 프롬프트에서 10 GB+)가 잡혔다가
        # 곧바로 버려져, 학습 잡과 GPU 를 공유할 때 OOM 의 원인이 된다. 결과는 동일.
        hidden_states = outputs[0][:, -1:, :]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()
        return outputs, logits


    def select_KV_Tree_decoding_stage(self, full_past_kv, new_kv, lookahead_size, method, max_capacity_prompts, all_query, 
                                      stage2_window_sizes, indices_kv):

        # -----------------------------------------------------------------
        # [혁신 포인트] 4단계: 자율 주행 Tree Cache 라우팅 및 128 KV 조립
        # 기존의 select_KV_decoding_stage 대신 Tree Cache가 개입합니다.
        # -----------------------------------------------------------------
        stage2_decode_kv = DynamicCache() # HuggingFace 포맷용 껍데기
        print("\n🌳 [Tree Cache 개입] Lookahead Query를 바탕으로 최적의 캐시를 찾거나 생성합니다...")

        cum_vote = None   # cross-layer voting: 하위 레이어 누적 cross-head consensus [bsz, L]

        for layer_idx in range(len(full_past_kv)):
            # 1. 3단계에서 생성된 "미래를 내다본 Query" 추출
            lookahead_query = new_kv.temp_local_window_query[layer_idx]

            # 2. 원본 무거운 과거 K, V
            past_k = full_past_kv.key_cache[layer_idx]
            past_v = full_past_kv.value_cache[layer_idx]

            mgr = self.tree_kv_managers[layer_idx]
            mgr.cum_vote = cum_vote                     # 하위 레이어 누적 vote 주입 (v8 선택 prior)
            mgr.last_vote = None
            # Consensus-Adaptive: Stage-1 추정 cap_eff(주 레버, 총 budget) + beta_final(보조) override
            cap_eff = getattr(self.config, '_cap_eff', None)
            if cap_eff is not None:
                mgr.max_capacity_prompt   = int(cap_eff)                    # 입력별 총 budget
                mgr.target_past_capacity  = int(cap_eff) - mgr.window_size  # pyramid base B
            est = getattr(self.config, '_beta_final_est', None)
            if est is not None:
                mgr.beta_final = max(float(est), 1.0)   # 모든 레이어 동일 → 입력당 글로벌 가파름
            # adaptive chunk (retrieval): 입력별 chunk 크기 override
            ceff = getattr(self.config, '_retrieval_chunk_eff', None)
            if ceff is not None:
                mgr.retrieval_chunk_size = int(ceff)
            if layer_idx == 0:
                print(f"[BF-apply] cap_eff={cap_eff} (→mgr.max_cap={mgr.max_capacity_prompt}) "
                      f"_beta_final_est={est} → mgr.beta_final={mgr.beta_final} chunk_eff={ceff}")

            # 3. 👑 트리 매니저에게 판단을 맡김 (자동 라우팅 & 조립)
            # - 매칭되는 indices 궤적이 있으면 연산 없이 즉시 128 KV 재사용 반환!
            # - 없으면 past_k, past_v를 128개로 압축하고 청크로 쪼개서 트리에 저장 후 반환!
            state_id, best_128_k, best_128_v = mgr.auto_route_and_build(
                past_key_states=past_k,
                past_value_states=past_v,
                new_query_states=lookahead_query,
                overlap_threshold=self.config.overlap_threshold, # 인덱스 겹침 85% 이상이면 재사용
                indices_kv=indices_kv
            )

            # 이 레이어의 cross-head vote 를 깊이로 누적 (다음 상위 레이어 prior)
            lv = getattr(mgr, 'last_vote', None)
            if lv is not None:
                cum_vote = lv if cum_vote is None else (cum_vote + lv)

            # 4. 반환된 128 KV를 디코딩에 사용할 수 있도록 HuggingFace Cache에 담음
            stage2_decode_kv.update(best_128_k, best_128_v, layer_idx)
            #print(f"\n🌳 [Tree Cache 압축] 크기: {stage2_decode_kv.get_seq_length(layer_idx=layer_idx)}")

        return stage2_decode_kv

    kv_len = past_key_values.get_seq_length()


    '''
    🎨 전체 흐름 시각화 (Prefill Stage: if kv_len == 0:)
    처음 긴 프롬프트가 들어왔을 때, 코드는 내부적으로 5단계의 마법을 부립니다.
    '''
    if kv_len == 0:

        '''
        1단계: 원본 프롬프트 전체 계산 (full_past_kv)
        먼저 들어온 긴 프롬프트를 온전히 다 읽고 전체 KV 캐시를 만듭니다
        '''
        past_key_values = DynamicCache_LAQ_Tree()
        outputs, logits = calc_logits(self, input_ids=input_ids, 
                                      attention_mask=attention_mask, 
                                      position_ids=position_ids, 
                                      past_key_values=past_key_values, 
                                      cache_position=cache_position)
        
        ori_logits = logits
        full_past_kv = outputs.past_key_values
        id0 = get_softmax_max_tokenid(logits, self.config.tokenizer)
        new_token = [id0]

        '''
        2단계: 1차 임시 압축 (stage1_decode_kv)
        미래의 단어를 빠르게 미리 만들어보기 위해, 무거운 전체 캐시를 잠시 가볍게 1차 압축합니다.
        '''
        # 적응 예산 B_eff 저장소 초기화(샘플마다) → Stage-1 이 채우고 Stage-2 가 읽음(중복 계산 회피)
        try:
            from pyramidkv.kv_cache_tree import _s2_budget_reset
            _s2_budget_reset()
        except Exception:
            pass
        stage1_decode_kv, indices_kv = select_KV_lookahead_tree_stage(full_past_kv, self.config)

        # adaptive chunk size: Stage-1 spread_ratio → Stage-2 grow_max_width 갱신
        _adaptive_W = getattr(self.config, '_adaptive_grow_max_width', None)
        if _adaptive_W is not None:
            for _tm in self.tree_kv_managers:
                _tm.grow_max_width = _adaptive_W
            self.config._adaptive_grow_max_width = None                # 다음 샘플을 위해 reset

        past_key_values = stage1_decode_kv
        
        '''
        3단계: 🔮 미래 토큰 미리보기 (Lookahead Generation Loop)
        일반적인 forward 함수에는 절대 없는 while 루프가 등장합니다. 
        모델 스스로 앞으로 나올 단어들을 lookahead_size 만큼 미리 추론해 봅니다.
        '''
        
        while len(new_token) <= self.config.lookahead_size:

            input_ids = torch.tensor([[new_token[-1]]], dtype=torch.long, device='cuda:0')
            attention_mask = torch.cat((attention_mask, torch.tensor([[1]], dtype=torch.long, device='cuda:0')), dim=1)
            position_ids = torch.tensor([[position_ids[0][-1]+1]], dtype=torch.long, device='cuda:0')
            cache_position = torch.tensor([cache_position[-1]+1], dtype=torch.long, device='cuda:0')
            outputs, logits = calc_logits(self, input_ids=input_ids, 
                                          attention_mask=attention_mask, 
                                          position_ids=position_ids, 
                                          past_key_values=past_key_values, 
                                          cache_position=cache_position)
            
            new_id = get_softmax_max_tokenid(logits, self.config.tokenizer)
            past_key_values = outputs.past_key_values
            if new_id == self.config.tokenizer.eos_token_id or len(new_token) == self.config.lookahead_size:
                break
            new_token.append(new_id)

        # update 
        # self.config.lookahead_size = len(new_token)

        '''
        4단계: 2차 최종 압축 (Stage 2 Decoding KV)
        이제 미리 만들어본 미래의 Query들을 바탕으로, 
        아까 1단계에서 저장해둔 원본 full_past_kv 중 진짜 중요한 정보가 무엇인지 정확하게 채점하여 최종 압축을 수행합니다.
        '''
        outputs.past_key_values = select_KV_Tree_decoding_stage(self, full_past_kv, 
                                                                past_key_values, len(new_token), 
                                                                self.config.lookahead_method, 
                                                                self.config.max_capacity_prompts, 
                                                                self.config.all_query, 
                                                                self.config.stage2_window_sizes, 
                                                                indices_kv)
        
        '''
        5단계: 원래 상태로 복구 및 반환
        내부적으로 미래를 훔쳐보는 작업을 끝냈으니, 
        마치 아무 일도 없었던 것처럼 제일 처음 계산했던 프롬프트의 결과(ori_logits)를 반환합니다. 
        단, 메모리(KV Cache)는 완벽하게 압축된 상태입니다.
        '''
        logits = ori_logits
        full_past_kv = None
        past_key_values = None
        outputs.past_key_values.tree_kv_managers = self.tree_kv_managers
        torch.cuda.empty_cache()       
    else:
        outputs, logits = calc_logits(self, input_ids=input_ids, 
                                      attention_mask=attention_mask, 
                                      position_ids=position_ids, 
                                      past_key_values=past_key_values, 
                                      cache_position=cache_position)
        
    '''
    기존 SnapKV 방식은 "정답은" 이라는 프롬프트의 맨 마지막 단어의 시선(Query)만으로 과거를 평가했습니다.
    하지만 "정답은" 이라는 단어 자체는 뜻이 없기 때문에, 정작 중요한 "수도"나 "대한민국"이라는 토큰을 실수로 지워버릴(Eviction) 위험이 큽니다.

    하지만 LAQ 코드의 while 루프를 통해 모델이 스스로 "서울" 이라는 단어를 미리 떠올려 본다면 어떨까요?
    "서울"이라는 단어는 당연히 "대한민국", "수도"라는 과거 토큰과 아주 강력한 연관성(Attention)을 가지게 됩니다. 
    따라서 미래의 단어를 조금만 미리 생성해 보고 그 시선(Lookahead Query)을 사용하면, 절대로 중요한 정보를 실수로 지우지 않게 됩니다. 
    결과적으로, else: 구문으로 빠지는 Decoding 단계에서는 엄청나게 가벼우면서도 핵심 정보가 100% 보존된 캐시를 사용하여 빠르고 정확하게 텍스트를 생성할 수 있게 됩니다.
    '''

    loss = None
    if labels is not None:
        raise ValueError('Not implemented')
        # # Shift so that tokens < n predict n
        # shift_logits = logits[..., :-1, :].contiguous()
        # shift_labels = labels[..., 1:].contiguous()
        # # Flatten the tokens
        # loss_fct = CrossEntropyLoss()
        # shift_logits = shift_logits.view(-1, self.config.vocab_size)
        # shift_labels = shift_labels.view(-1)
        # # Enable model parallelism
        # shift_labels = shift_labels.to(shift_logits.device)
        # loss = loss_fct(shift_logits, shift_labels)

    if not return_dict:
        raise ValueError('Not implemented')

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )