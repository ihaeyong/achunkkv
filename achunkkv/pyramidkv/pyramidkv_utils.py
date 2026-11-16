import torch
import time
import torch.nn.functional as F
import torch.nn as nn
import math

from typing import List, Iterable, Dict, Any


from typing import List, Optional, Tuple
from transformers.cache_utils import Cache

def key_pruner_query_driven(kv_states, q_states, recent_size=128, ratio=0.3):
    _, _, seqlen, head_dim = kv_states.shape
    k = int(head_dim * ratio)
    # new efficient implementation
    queries_norm = torch.pow(q_states[..., -32:, :], 2).mean(dim=2)
    keys_norm = torch.pow(kv_states, 2).mean(dim=2)
    key = queries_norm * keys_norm
    _, indices = torch.topk(key, k, dim=-1, largest=False)
    keep_idx = indices.sort().values
    mask = torch.zeros(key.shape, dtype=torch.bool).to(kv_states.device)
    mask = mask.scatter_(-1, keep_idx, 1)                   
    mask_k = mask.unsqueeze(2).expand(-1, -1, seqlen - recent_size, -1)

    return kv_states[:, :, :seqlen - recent_size, :][~mask_k].reshape(1,-1,seqlen - recent_size,head_dim-k), kv_states[:, :, seqlen - recent_size:, :], ~mask
    

class DynamicCache_LAQ_Tree(Cache):
    """
    A cache that grows dynamically as more tokens are generated. This is the default for generative models.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.

    Example:

        ```python
        >>> from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

        >>> inputs = tokenizer(text="My name is Qwen2", return_tensors="pt")

        >>> # Prepare a cache class and pass it to model's forward
        >>> past_key_values = DynamicCache()
        >>> outputs = model(**inputs, past_key_values=past_key_values, use_cache=True)
        >>> outputs.past_key_values # access cache filled with key/values from generation
        DynamicCache()
        ```
    """

    def __init__(self, _distributed_cache_data: Iterable = None, num_road: int = 4) -> None:
        super().__init__()
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.temp_local_window_query: List[torch.Tensor] = []
        self.num_road = num_road

        self.tree_kv_managers = None

        # `_distributed_cache_data` was originally added for compatibility with `torch.distributed` (DDP). See #36121
        # and #36373 for more information. In a nutshell, it is `map(gather_map, zip(*caches))`, i.e. each item in the
        # iterable contains the key and value states for a layer gathered across replicas by torch.distributed
        # (shape=[global batch size, num_heads, seq_len, head_dim]).
        # WARNING: `_distributed_cache_data` must be the first argument in `__init__`, otherwise we'll break
        # compatibility. The name of the argument doesn't matter.
        if _distributed_cache_data is not None:
            for key_states, value_states in _distributed_cache_data:
                self.key_cache.append(key_states)
                self.value_cache.append(value_states)

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor]]:
        """
        Support for backwards-compatible `past_key_value` indexing, e.g. `past_key_value[0][0].shape[2]` to get the
        sequence length.
        """
        if layer_idx < len(self):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def __iter__(self):
        """
        Support for backwards-compatible `past_key_value` iteration, e.g. `for x in past_key_value:` to iterate over
        keys and values
        """
        for layer_idx in range(len(self)):
            yield (self.key_cache[layer_idx], self.value_cache[layer_idx])

    def __len__(self):
        """
        Support for backwards-compatible `past_key_value` length, e.g. `len(past_key_value)`. This value corresponds
        to the number of layers in the model.
        """
        return len(self.key_cache)

    def update(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        window_size: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `DynamicCache`.

        Return:
            A tuple containing the updated key and value states.
        """
        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        # Update the cache
        if key_states is not None:
            # print(key_states.shape)
            # key_states = key_states.mean(dim=0, keepdim=True)
            # key_states = key_states.repeat(self.num_road, 1, 1, 1)
            # value_states = value_states.mean(dim=0, keepdim=True)
            # value_states = value_states.repeat(self.num_road, 1, 1, 1)
            
            # 1. 스킵된 레이어가 있다면 빈 텐서로 채워줌
            if len(self.key_cache) <= layer_idx:
                # There may be skipped layers, fill them with empty lists
                for _ in range(len(self.key_cache), layer_idx):
                    self.key_cache.append(torch.tensor([]))
                    self.value_cache.append(torch.tensor([]))
                self.key_cache.append(key_states)
                self.value_cache.append(value_states)
                self.temp_local_window_query.append(query_states[:,:,-window_size:,:])
                # print(window_size)
                # print(query_states[:,:,-window_size:,:].shape)
                # input()
            
            # 2. 스킵되어 빈 텐서만 들어가 있던 레이어인 경우 덮어쓰기
            elif (
                not self.key_cache[layer_idx].numel()  # prefers not t.numel() to len(t) == 0 to export the model
            ):  # fills previously skipped layers; checking for tensor causes errors
                self.key_cache[layer_idx] = key_states
                self.value_cache[layer_idx] = value_states

            # 3. 이미 데이터가 있는 경우 새로운 상태를 이어붙임 (Concatenate)
            else:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
                self.temp_local_window_query[layer_idx] = torch.cat([self.temp_local_window_query[layer_idx], query_states], dim=-2)


        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        is_empty_layer = (
            len(self.key_cache) == 0  # no cache in any layer
            or len(self.key_cache) <= layer_idx  # skipped `layer_idx` and hasn't run a layer with cache after it
            or not self.key_cache[layer_idx].numel()  # the layer has no cache
        )
        layer_seq_length = self.key_cache[layer_idx].shape[-2] if not is_empty_layer else 0
        return layer_seq_length

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states. DynamicCache does not have a maximum length."""
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object. DynamicCache does not have a maximum length."""
        return None

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        """Converts the `DynamicCache` instance into the its equivalent in the legacy cache format. Used for
        backward compatibility."""
        legacy_cache = ()
        for layer_idx in range(len(self)):
            legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache
    
    def choose_last_kv(self, index):
        for i in range(len(self.key_cache)):
            for num in range(self.num_road):
                self.key_cache[i][num,:,-1,:] = self.key_cache[i][index,:,-1,:]
                self.value_cache[i][num,:,-1,:] = self.value_cache[i][index,:,-1,:]

    def merge_last_kv(self, weigeht):
        for i in range(len(self.key_cache)):
            merge_key = (self.key_cache[i][:,:,-1,:] * weigeht.view(-1,1,1)).sum(dim=0)
            merge_value = (self.value_cache[i][:,:,-1,:] * weigeht.view(-1,1,1)).sum(dim=0)
            # print(merge_key.shape)
            # input()
            for num in range(self.num_road):
                # merge_key = 
                self.key_cache[i][num,:,-1,:] = merge_key
                self.value_cache[i][num,:,-1,:] = merge_value

    def cover_last_kv(self, k, v, layer_idx):
        self.key_cache[layer_idx][:,:,-1,:] = k
        self.value_cache[layer_idx][:,:,-1,:] = v

class DynamicCache_LAQ(Cache):
    """
    A cache that grows dynamically as more tokens are generated. This is the default for generative models.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.

    Example:

        ```python
        >>> from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

        >>> inputs = tokenizer(text="My name is Qwen2", return_tensors="pt")

        >>> # Prepare a cache class and pass it to model's forward
        >>> past_key_values = DynamicCache()
        >>> outputs = model(**inputs, past_key_values=past_key_values, use_cache=True)
        >>> outputs.past_key_values # access cache filled with key/values from generation
        DynamicCache()
        ```
    """

    def __init__(self, _distributed_cache_data: Iterable = None, num_road: int = 4) -> None:
        super().__init__()
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.temp_local_window_query: List[torch.Tensor] = []
        self.num_road = num_road

        # `_distributed_cache_data` was originally added for compatibility with `torch.distributed` (DDP). See #36121
        # and #36373 for more information. In a nutshell, it is `map(gather_map, zip(*caches))`, i.e. each item in the
        # iterable contains the key and value states for a layer gathered across replicas by torch.distributed
        # (shape=[global batch size, num_heads, seq_len, head_dim]).
        # WARNING: `_distributed_cache_data` must be the first argument in `__init__`, otherwise we'll break
        # compatibility. The name of the argument doesn't matter.
        if _distributed_cache_data is not None:
            for key_states, value_states in _distributed_cache_data:
                self.key_cache.append(key_states)
                self.value_cache.append(value_states)

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor]]:
        """
        Support for backwards-compatible `past_key_value` indexing, e.g. `past_key_value[0][0].shape[2]` to get the
        sequence length.
        """
        if layer_idx < len(self):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def __iter__(self):
        """
        Support for backwards-compatible `past_key_value` iteration, e.g. `for x in past_key_value:` to iterate over
        keys and values
        """
        for layer_idx in range(len(self)):
            yield (self.key_cache[layer_idx], self.value_cache[layer_idx])

    def __len__(self):
        """
        Support for backwards-compatible `past_key_value` length, e.g. `len(past_key_value)`. This value corresponds
        to the number of layers in the model.
        """
        return len(self.key_cache)

    def update(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        window_size: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `DynamicCache`.

        Return:
            A tuple containing the updated key and value states.
        """
        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        # Update the cache
        if key_states is not None:
            # print(key_states.shape)
            # key_states = key_states.mean(dim=0, keepdim=True)
            # key_states = key_states.repeat(self.num_road, 1, 1, 1)
            # value_states = value_states.mean(dim=0, keepdim=True)
            # value_states = value_states.repeat(self.num_road, 1, 1, 1)
            if len(self.key_cache) <= layer_idx:
                # There may be skipped layers, fill them with empty lists
                for _ in range(len(self.key_cache), layer_idx):
                    self.key_cache.append(torch.tensor([]))
                    self.value_cache.append(torch.tensor([]))
                self.key_cache.append(key_states)
                self.value_cache.append(value_states)
                self.temp_local_window_query.append(query_states[:,:,-window_size:,:])
                # print(window_size)
                # print(query_states[:,:,-window_size:,:].shape)
                # input()
            elif (
                not self.key_cache[layer_idx].numel()  # prefers not t.numel() to len(t) == 0 to export the model
            ):  # fills previously skipped layers; checking for tensor causes errors
                self.key_cache[layer_idx] = key_states
                self.value_cache[layer_idx] = value_states
            else:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
                self.temp_local_window_query[layer_idx] = torch.cat([self.temp_local_window_query[layer_idx], query_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        is_empty_layer = (
            len(self.key_cache) == 0  # no cache in any layer
            or len(self.key_cache) <= layer_idx  # skipped `layer_idx` and hasn't run a layer with cache after it
            or not self.key_cache[layer_idx].numel()  # the layer has no cache
        )
        layer_seq_length = self.key_cache[layer_idx].shape[-2] if not is_empty_layer else 0
        return layer_seq_length

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states. DynamicCache does not have a maximum length."""
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object. DynamicCache does not have a maximum length."""
        return None

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        """Converts the `DynamicCache` instance into the its equivalent in the legacy cache format. Used for
        backward compatibility."""
        legacy_cache = ()
        for layer_idx in range(len(self)):
            legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache
    
    def choose_last_kv(self, index):
        for i in range(len(self.key_cache)):
            for num in range(self.num_road):
                self.key_cache[i][num,:,-1,:] = self.key_cache[i][index,:,-1,:]
                self.value_cache[i][num,:,-1,:] = self.value_cache[i][index,:,-1,:]

    def merge_last_kv(self, weigeht):
        for i in range(len(self.key_cache)):
            merge_key = (self.key_cache[i][:,:,-1,:] * weigeht.view(-1,1,1)).sum(dim=0)
            merge_value = (self.value_cache[i][:,:,-1,:] * weigeht.view(-1,1,1)).sum(dim=0)
            # print(merge_key.shape)
            # input()
            for num in range(self.num_road):
                # merge_key = 
                self.key_cache[i][num,:,-1,:] = merge_key
                self.value_cache[i][num,:,-1,:] = merge_value

    def cover_last_kv(self, k, v, layer_idx):
        self.key_cache[layer_idx][:,:,-1,:] = k
        self.value_cache[layer_idx][:,:,-1,:] = v
            
        

    # @classmethod
    # def from_legacy_cache(cls, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "DynamicCache":
    #     """Converts a cache in the legacy cache format into an equivalent `DynamicCache`. Used for
    #     backward compatibility."""
    #     cache = cls()
    #     if past_key_values is not None:
    #         for layer_idx in range(len(past_key_values)):
    #             key_states, value_states = past_key_values[layer_idx]
    #             cache.update(key_states, value_states, layer_idx)
    #     return cache

    # def crop(self, max_length: int):
    #     """Crop the past key values up to a new `max_length` in terms of tokens. `max_length` can also be
    #     negative to remove `max_length` tokens. This is used in assisted decoding and contrastive search."""
    #     # In case it is negative
    #     if max_length < 0:
    #         max_length = self.get_seq_length() - abs(max_length)

    #     if self.get_seq_length() <= max_length:
    #         return

    #     self._seen_tokens = max_length
    #     for idx in range(len(self.key_cache)):
    #         if self.key_cache[idx].numel():
    #             self.key_cache[idx] = self.key_cache[idx][..., :max_length, :]
    #             self.value_cache[idx] = self.value_cache[idx][..., :max_length, :]

    # def batch_split(self, full_batch_size: int, split_size: int) -> List["DynamicCache"]:
    #     """Split the current instance into a list of `DynamicCache` by the batch size. This will be used by
    #     `_split_model_inputs()` in `generation.utils`"""
    #     out = []
    #     for i in range(0, full_batch_size, split_size):
    #         current_split = DynamicCache()
    #         current_split._seen_tokens = self._seen_tokens
    #         current_split.key_cache = [tensor[i : i + split_size] for tensor in self.key_cache]
    #         current_split.value_cache = [tensor[i : i + split_size] for tensor in self.value_cache]
    #         out.append(current_split)
    #     return out

    # @classmethod
    # def from_batch_splits(cls, splits: List["DynamicCache"]) -> "DynamicCache":
    #     """This is the opposite of the above `batch_split()` method. This will be used by `stack_model_outputs` in
    #     `generation.utils`"""
    #     cache = cls()
    #     for idx in range(len(splits[0])):
    #         key_cache = [current.key_cache[idx] for current in splits if current.key_cache[idx].numel()]
    #         value_cache = [current.value_cache[idx] for current in splits if current.value_cache[idx].numel()]
    #         if key_cache != []:
    #             layer_keys = torch.cat(key_cache, dim=0)
    #             layer_values = torch.cat(value_cache, dim=0)
    #             cache.update(layer_keys, layer_values, idx)
    #     return cache

    # def batch_repeat_interleave(self, repeats: int):
    #     """Repeat the cache `repeats` times in the batch dimension. Used in contrastive search."""
    #     for layer_idx in range(len(self)):
    #         self.key_cache[layer_idx] = self.key_cache[layer_idx].repeat_interleave(repeats, dim=0)
    #         self.value_cache[layer_idx] = self.value_cache[layer_idx].repeat_interleave(repeats, dim=0)

    # def batch_select_indices(self, indices: torch.Tensor):
    #     """Only keep the `indices` in the batch dimension of the cache. Used in contrastive search."""
    #     for layer_idx in range(len(self)):
    #         self.key_cache[layer_idx] = self.key_cache[layer_idx][indices, ...]
    #         self.value_cache[layer_idx] = self.value_cache[layer_idx][indices, ...]

def merge_kv(key_states, value_states, indices, window_size, merge):
    # merge methods in LOOK-M 

    bsz, num_heads, k_len, head_dim = key_states.shape

    # kv-selected
    selected_keys = key_states.gather(dim=2, index=indices)  # [bsz, num_heads, topk_len, head_dim]
    selected_values = value_states.gather(dim=2, index=indices)  # [bsz, num_heads, topk_len, head_dim]

    # kv-drop
    all_indices = torch.arange(k_len, device=key_states.device).unsqueeze(0).unsqueeze(0).expand(bsz, num_heads, k_len)
    all_indices_flattened = all_indices.flatten()  # [bsz * num_heads * (k_len-window_size)]
    selected_indices_flattened = indices.flatten()  # [bsz * num_heads * topk_len]
    is_selected = torch.isin(all_indices_flattened, selected_indices_flattened)
    drop_indices_flattened = all_indices_flattened[~is_selected] 
    drop_len = drop_indices_flattened.shape[0] // (all_indices.shape[0] * all_indices.shape[1])
    drop_indices = drop_indices_flattened.reshape(all_indices.shape[0], all_indices.shape[1], drop_len) # [bsz * num_heads * (k_len-window_size-topk_len)]
    drop_indices = drop_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)  # [bsz, num_heads, (k_len-window_size-topk_len), head_dim]
    drop_keys = key_states.gather(dim=2, index=drop_indices)
    drop_values = value_states.gather(dim=2, index=drop_indices)

    # kv-recent
    recent_keys = key_states[:, :, -window_size:, :]

    ##### apply merge #####
    # prepare for merge
    k_hh_pruned = drop_keys  # [bsz, num_heads, k_len-topk_len-window_size, head_dim]
    k_hh_recent = torch.cat([recent_keys, selected_keys], dim=2)  # [bsz, num_heads, topk_len+window_size, head_dim]
    v_hh_pruned = drop_values  # [bsz, num_heads, k_len-topk_len-window_size, head_dim]
    v_hh_recent = torch.cat([selected_values, value_states[:, :, -window_size:, :]], dim=2)  # [bsz, num_heads, topk_len+window_size, head_dim]
    # similarity matrix
    similarity = (k_hh_pruned / torch.norm(k_hh_pruned, dim=-1).unsqueeze(-1).repeat(1, 1, 1, 128)) @ ((k_hh_recent / (torch.norm(k_hh_recent, dim=-1).unsqueeze(-1).repeat(1, 1, 1, 128))).transpose(-1, -2)) # cosin
    max_values, max_indices = similarity.max(dim=-1)

    # pivot merge
    if merge=="pivot":
        print("Pivot merge")
        merged_indices = max_indices.unsqueeze(-1).repeat(1, 1, 1, 128)
        k_hh_selected = torch.gather(input=k_hh_recent, dim=2, index=merged_indices)
        k_hh_merged = (k_hh_pruned + k_hh_selected)/2
        k_hh_recent = torch.scatter_reduce(input=k_hh_recent, dim=2, index=merged_indices, src=k_hh_merged, reduce='mean', include_self=True) # include_self=True seems decrease the performance
        v_hh_selected = torch.gather(input=v_hh_recent, dim=2, index=merged_indices)
        v_hh_merged = (v_hh_pruned + v_hh_selected)/2
        v_hh_recent = torch.scatter_reduce(input=v_hh_recent, dim=2, index=merged_indices, src=v_hh_merged, reduce='mean', include_self=True)
    else:
        raise ValueError('Merge method not supported')
        
    # TODO: other merge strategies
    # average merge
    # weight merge

    return k_hh_recent, v_hh_recent


class PyramidKVCluster():
    def __init__(self, num_hidden_layers = 32, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', beta = 20,
                 layer_idx=None, merge = None, lookahead_size = 8, xlayer_alpha = 0.0):

        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers

        self.steps = -1
        self.beta = beta

        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge
        self.lookahead_size = lookahead_size
        self.indices = None
        # cross-layer voting: 하위 레이어 누적 cross-head consensus 를 현재 attn_cache 에 prior 로 가산
        self.xlayer_alpha = xlayer_alpha
        self.cum_vote     = None    # 하위 레이어 누적 vote [bsz, L_ctx] (루프가 주입)
        self.last_vote    = None    # 이 레이어 cross-head vote [bsz, L_ctx] (루프가 누적)

    def _xlayer_bias_and_vote(self, attn_cache, budget):
        """cross-layer voting (reserve/force): (1) 이 레이어 cross-head consensus(unbiased)를 last_vote 로 저장,
           (2) 하위 누적 vote(cum_vote)가 강한데 attn 만으로 안 뽑히는 토큰을 budget 내에 강제 추가.
           n_reserve = round(alpha * budget) 슬롯을 top-cum_vote 토큰에 부여(attn_cache.amax+ 큰 boost). 반환: biased attn_cache."""
        L = attn_cache.shape[-1]
        k = max(1, min(int(budget), L))
        idx = attn_cache.topk(k, dim=-1).indices                       # [bsz, h, k] (unbiased)
        vf  = torch.zeros_like(attn_cache)
        vf.scatter_(-1, idx, 1.0)
        self.last_vote = vf.sum(dim=1).detach()                        # [bsz, L] cross-head consensus
        cv    = getattr(self, 'cum_vote', None)
        alpha = getattr(self, 'xlayer_alpha', 0.0)
        if cv is not None and alpha > 0.0:
            n_reserve = max(0, min(int(round(alpha * k)), k))
            if n_reserve > 0:
                topcv_idx = cv.to(attn_cache.device).topk(n_reserve, dim=-1).indices  # [bsz, n_reserve]
                # attn_cache 최대값보다 큰 boost → 후속 topk 가 prior 토큰을 budget 내에 강제 포함
                boost = attn_cache.amax(dim=-1, keepdim=True).detach() + 1.0          # [bsz,h,1]
                prior_mask = torch.zeros(attn_cache.shape[0], L,
                                         device=attn_cache.device, dtype=attn_cache.dtype)
                prior_mask.scatter_(-1, topcv_idx, 1.0)                # [bsz, L]
                attn_cache = attn_cache + boost * prior_mask.unsqueeze(1)             # [bsz,h,L]
        return attn_cache

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge
    
    def get_indices(self):
        return self.indices

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):

        # check if prefix phase
        #assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        kv_len = key_states.shape[-2]   # 실제 KV 시퀀스 길이

        B = self.max_capacity_prompt - self.window_size
        min_num = max(1, int(B // self.beta))
        max_num = max(min_num, int(2 * B - B // self.beta))
        steps = (max_num - min_num) / max(self.num_hidden_layers - 1, 1)   # float steps: 평균 = B (총합 = B·N)
        max_capacity_prompt = int(max(min_num, round(max_num - self.layer_idx * steps)))  # 레이어별 budget

        print(f"PyramidKV @ layer [{self.layer_idx}] max_capacity_prompt {max_capacity_prompt}")

        num_context = max(kv_len - self.window_size, 0)

        # 시퀀스가 레이어별 budget보다 짧으면 context 토큰 전체를 indices로 설정
        if num_context <= max_capacity_prompt:
            self.indices = torch.arange(
                num_context, device=key_states.device, dtype=torch.long
            ).view(1, 1, -1).expand(bsz, num_heads, -1).contiguous()
            return key_states, value_states

        # topk가 실제 가용 토큰을 초과하지 않도록 clamp
        max_capacity_prompt = min(max_capacity_prompt, num_context)

        if q_len < (self.max_capacity_prompt - self.window_size) * 2:
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            #indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            attn_cache = self._xlayer_bias_and_vote(attn_cache, max_capacity_prompt)
            indices = attn_cache.topk(max_capacity_prompt, dim=-1).indices
            self.indices = indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            
            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states
        else:
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            attn_cache = self._xlayer_bias_and_vote(attn_cache, max_capacity_prompt)
            indices = attn_cache.topk(max_capacity_prompt, dim=-1).indices
            self.indices = indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states

    def update_kv_LAQ(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        """
        SnapKVCluster.update_kv_LAQ (lookahead 윈도우 스코어링) + PyramidKV 레이어별 budget.
          - 스코어링 윈도우: all_window_size = window_size + lookahead_size  (LAQ pseudo-future query 포함)
          - budget: update_kv 와 동일한 PyramidKV 공식 (얕은 레이어 ↑ / 깊은 레이어 ↓)
        반환: 압축된 (key_states, value_states). self.indices 에 선택 인덱스 저장 (get_indices 용).
        """
        bsz, num_heads, q_len, head_dim = query_states.shape
        kv_len = key_states.shape[-2]

        # PyramidKV 레이어별 budget (update_kv 와 동일 공식; context 토큰 수)
        B = self.max_capacity_prompt - self.window_size
        min_num = max(1, int(B // self.beta))
        max_num = max(min_num, int(2 * B - B // self.beta))
        steps   = (max_num - min_num) / max(self.num_hidden_layers - 1, 1)   # float steps: 평균 = B (총합 = B·N)
        max_capacity_prompt = int(max(min_num, round(max_num - self.layer_idx * steps)))  # 레이어별 budget

        print(f"PyramidKV-LAQ @ layer [{self.layer_idx}] max_capacity_prompt {max_capacity_prompt} "
              f"window {self.window_size} lookahead {self.lookahead_size}")

        num_context = max(kv_len - self.window_size, 0)

        # 시퀀스가 레이어별 budget 보다 짧으면 context 토큰 전체를 indices 로
        if num_context <= max_capacity_prompt:
            self.indices = torch.arange(
                num_context, device=key_states.device, dtype=torch.long
            ).view(1, 1, -1).expand(bsz, num_heads, -1).contiguous()
            return key_states, value_states

        # budget 가 가용 context 토큰을 넘지 않도록 clamp
        max_capacity_prompt = min(max_capacity_prompt, num_context)

        # ── LAQ 스코어링: lookahead 윈도우 포함 ──────────────────────────
        all_window_size = self.window_size + self.lookahead_size

        attn_weights = torch.matmul(query_states[..., -all_window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
        mask = torch.full((all_window_size, all_window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
        mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(attn_weights.device)
        attention_mask = mask[None, None, :, :]

        attn_weights[:, :, -all_window_size:, -all_window_size:] += attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        if self.window_size == 0:
            attn_weights_sum = attn_weights[:, :, -all_window_size:, :].sum(dim = -2)
        else:
            attn_weights_sum = attn_weights[:, :, -all_window_size:, :-self.window_size].sum(dim = -2)

        if self.pooling == 'avgpool':
            attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
        elif self.pooling == 'maxpool':
            attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
        else:
            raise ValueError('Pooling method not supported')

        attn_cache = self._xlayer_bias_and_vote(attn_cache, max_capacity_prompt)
        indices = attn_cache.topk(max_capacity_prompt, dim=-1).indices
        self.indices = indices
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        if self.merge is not None:
            key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
            return key_states, value_states

        if self.window_size == 0:
            key_states   = key_states.gather(dim = 2, index = indices)
            value_states = value_states.gather(dim = 2, index = indices)
        else:
            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states   = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)

        return key_states, value_states


class AdaptivePyramidKVCluster():
    """
    PyramidKVCluster 의 레이어별 budget 을, layer_idx 고정 pyramid 대신
    해당 레이어의 attention 집중도(참여율)로 데이터 기반 결정한다.

        budget_ℓ = clip( eff_ℓ ,  B//beta ,  2B − B//beta ),    B = max_capacity_prompt − window_size
        eff_ℓ    = (Σ_t a_ℓ(t))² / Σ_t a_ℓ(t)²   (pooled importance score 의 참여율 = 유효 토큰 수)

    - snapkv(균일)·pyramidkv(고정 pyramid) 의 입력 적응형 일반화.
    - budget 범위가 pyramidkv 와 동일 [min_num, max_num] 이라 레이어당 메모리 상한이 같다.
    - per-layer 자체 결정(2-pass 불필요)이라 cluster 로 동작. (총합은 [N·min_num, N·max_num] 범위에서
      입력에 따라 변동 — 정확한 N·B 보존이 필요하면 전역 정규화 버전을 써야 함.)
    - update_kv: local window 스코어링 / update_kv_LAQ: lookahead window 스코어링.
    """
    def __init__(self, num_hidden_layers = 32, window_size = 64, max_capacity_prompt = 256 + 64,
                 kernel_size = 5, pooling = 'avgpool', beta = 20, layer_idx = None, merge = None,
                 lookahead_size = 8, head_agg = 'perhead', num_key_value_groups = 1):
        self.layer_idx          = layer_idx
        self.num_hidden_layers  = num_hidden_layers
        self.beta               = beta
        self.window_size        = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size        = kernel_size
        self.pooling            = pooling
        self.merge              = merge
        self.lookahead_size     = lookahead_size
        # 토큰 선택 단위: 'perhead'(헤드별) / 'group'(GQA 그룹 공유) / 'layer'(전 헤드 공유)
        self.head_agg               = head_agg
        self.num_key_value_groups   = num_key_value_groups   # n_rep (= num_attn_heads / num_kv_heads)
        self.indices            = None

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def get_indices(self):
        return self.indices

    # ── 전역 배분용 public API (2-pass) ───────────────────────────────
    def score(self, key_states, query_states, laq=False):
        """pooled importance score 와 demand(=유효 토큰 수)를 반환. 압축은 안 함.
           laq=True → lookahead window(window+lookahead) 스코어링."""
        score_window = (self.window_size + self.lookahead_size) if laq else self.window_size
        pooled = self._pooled(key_states, query_states, score_window)
        num = (pooled.sum(dim=-1)) ** 2
        den = (pooled ** 2).sum(dim=-1).clamp(min=1e-9)
        demand = (num / den).mean().item()
        return pooled, demand

    def compress(self, key_states, value_states, pooled, budget):
        """allocator 가 정한 budget 으로 압축 (self.indices 저장)."""
        return self._compress(key_states, value_states, pooled, budget)

    # ── 내부: pooled importance score (압축 없이 점수만) ──────────────
    def _pooled(self, key_states, query_states, score_window):
        head_dim = key_states.shape[-1]
        score_window = min(score_window, query_states.shape[-2])
        attn_weights = torch.matmul(query_states[..., -score_window:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
        mask = torch.full((score_window, score_window), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
        mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(attn_weights.device)
        attn_weights[:, :, -score_window:, -score_window:] += mask[None, None, :, :]
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        if self.window_size == 0:
            attn_sum = attn_weights[:, :, -score_window:, :].sum(dim=-2)
        else:
            attn_sum = attn_weights[:, :, -score_window:, :-self.window_size].sum(dim=-2)
        if self.pooling == 'avgpool':
            pooled = F.avg_pool1d(attn_sum, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        elif self.pooling == 'maxpool':
            pooled = F.max_pool1d(attn_sum, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        else:
            raise ValueError('Pooling method not supported')
        return self._aggregate_pooled(pooled)

    # ── 내부: head_agg 에 따라 pooled score 를 그룹/레이어 단위로 집계 후 broadcast ──
    #   broadcast 결과를 그대로 topk 하면, 같은 그룹(또는 전 헤드)이 동일 토큰을 선택하게 됨.
    def _aggregate_pooled(self, pooled):
        mode = getattr(self, 'head_agg', 'perhead')
        if mode == 'perhead':
            return pooled
        bsz, H, L = pooled.shape
        if mode == 'layer':
            agg = pooled.mean(dim=1, keepdim=True)                 # [bsz, 1, L]
            return agg.expand(bsz, H, L).contiguous()
        if mode == 'group':
            g = max(1, int(self.num_key_value_groups))             # n_rep
            if g <= 1 or H % g != 0:
                return pooled                                       # 그룹 구조 불명확하면 perhead
            n_kv = H // g
            agg = pooled.view(bsz, n_kv, g, L).mean(dim=2, keepdim=True)   # 그룹 내 평균
            return agg.expand(bsz, n_kv, g, L).reshape(bsz, H, L).contiguous()
        return pooled

    # ── 내부: 집중도(참여율) → budget (pyramidkv 범위로 clip) ─────────
    def _adaptive_budget(self, pooled):
        B = self.max_capacity_prompt - self.window_size
        min_num = max(1, B // max(self.beta, 1))
        max_num = max(min_num, 2 * B - min_num)
        num = (pooled.sum(dim=-1)) ** 2
        den = (pooled ** 2).sum(dim=-1).clamp(min=1e-9)
        eff = (num / den).mean().item()                       # 유효 토큰 수 (배치·헤드 평균)
        return int(min(max(round(eff), min_num), max_num))

    # ── 내부: 선택 인덱스로 K/V 압축 (+ recent window) ───────────────
    def _compress(self, key_states, value_states, pooled, budget):
        L = pooled.shape[-1]
        budget = max(min(budget, L), 1)
        indices = pooled.topk(budget, dim=-1).indices
        indices = indices.sort(dim=-1).values
        self.indices = indices
        head_dim = key_states.shape[-1]
        idx_exp = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        if self.merge is not None:
            return merge_kv(key_states, value_states, idx_exp, self.window_size, self.merge)
        if self.window_size == 0:
            return key_states.gather(dim=2, index=idx_exp), value_states.gather(dim=2, index=idx_exp)
        k_past = key_states[:, :, :-self.window_size, :].gather(dim=2, index=idx_exp)
        v_past = value_states[:, :, :-self.window_size, :].gather(dim=2, index=idx_exp)
        k_cur = key_states[:, :, -self.window_size:, :]
        v_cur = value_states[:, :, -self.window_size:, :]
        return torch.cat([k_past, k_cur], dim=2), torch.cat([v_past, v_cur], dim=2)

    def _run(self, key_states, query_states, value_states, score_window, tag):
        kv_len = key_states.shape[-2]
        num_context = max(kv_len - self.window_size, 0)
        if num_context == 0:
            self.indices = torch.zeros(key_states.shape[0], key_states.shape[1], 0,
                                       device=key_states.device, dtype=torch.long)
            return key_states, value_states
        pooled = self._pooled(key_states, query_states, score_window)
        budget = self._adaptive_budget(pooled)
        print(f"AdaptivePyramidKV{tag} @ layer [{self.layer_idx}] budget {budget} "
              f"(window {self.window_size}, ctx {num_context})")
        return self._compress(key_states, value_states, pooled, budget)

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        # local window 스코어링
        return self._run(key_states, query_states, value_states, self.window_size, '')

    def update_kv_LAQ(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        # lookahead window 스코어링
        return self._run(key_states, query_states, value_states,
                         self.window_size + self.lookahead_size, '-LAQ')


def _seedgrow_select(sc, B, tau=0.3, W=1, floor_mult=1.0):
    """1D numpy 점수 배열에서 seedgrow로 최대 B개 인덱스 선택 (pyramidkv_utils 로컬 버전)."""
    import numpy as np
    L = len(sc)
    Bb = min(B, L)
    order = np.argsort(-sc)
    kf = min(int(round(floor_mult * Bb)), L - 1)
    floor_val = sc[order[kf]]
    sel = np.zeros(L, dtype=bool); cnt = 0
    for seed in order:
        if cnt >= Bb: break
        if sel[seed]: continue
        thr = max(tau * sc[seed], floor_val)
        sel[seed] = True; cnt += 1; w = 1
        j = seed + 1
        while cnt < Bb and w < W and j < L and not sel[j] and sc[j] >= thr:
            sel[j] = True; cnt += 1; w += 1; j += 1
        j = seed - 1
        while cnt < Bb and w < W and j >= 0 and not sel[j] and sc[j] >= thr:
            sel[j] = True; cnt += 1; w += 1; j -= 1
    return np.nonzero(sel)[0]


class SnapKVCluster():
    def __init__(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5,
                 pooling = 'avgpool', merge = None, recent_size = 32,
                 ratio =  0.4, lookahead_size = 8, layer_idx=0):

        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge
        self.recent_size = recent_size
        self.ratio = ratio
        self.lookahead_size = lookahead_size
        self.layer_idx = layer_idx
        self.indices = None

    def get_indices(self):
        return self.indices

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge
        # self.ratio = ratio
        # self.recent_size = recent_size

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        

        bsz, num_heads, q_len, head_dim = query_states.shape
        q_len = key_states.shape[-2]
        print(f"SnapKV max_capacity_prompt {self.max_capacity_prompt} local_window_size {self.window_size}")

        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)

            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]


            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            self.indices = indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states
        
        
        
    def update_kv_LAQ(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        
        # check if prefix phase
        # assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        q_len = key_states.shape[-2]
        
        print(f"SnapKV max_capacity_prompt {self.max_capacity_prompt} loacal_wind_size {self.window_size} lookahead_size {self.lookahead_size}")
        
        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            all_window_size = self.window_size + self.lookahead_size 

            attn_weights = torch.matmul(query_states[..., -all_window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((all_window_size, all_window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -all_window_size:, -all_window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

            if self.window_size == 0:
                attn_weights_sum = attn_weights[:, :, -all_window_size:, : ].sum(dim = -2)
            else:
                attn_weights_sum = attn_weights[:, :, -all_window_size:, : -self.window_size].sum(dim = -2)
            

            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            self.indices = indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)


            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states


            if self.window_size == 0:
                k_past_compress = key_states[:, :, :, :].gather(dim = 2, index = indices)
                v_past_compress = value_states[:, :, :, :].gather(dim = 2, index = indices)
                key_states = k_past_compress
                value_states = v_past_compress
            else:
                k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
                v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
                k_cur = key_states[:, :, -self.window_size:, :]
                v_cur = value_states[:, :, -self.window_size:, :]

                key_states = torch.cat([k_past_compress, k_cur], dim = 2)
                value_states = torch.cat([v_past_compress, v_cur], dim = 2)

            return key_states, value_states
        
    def get_indices(self):
        
        return self.indices


    def update_think(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        
        # check if prefix phase
        assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        
        print(f"SnapKV max_capacity_prompt {self.max_capacity_prompt}")
        
        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            kv_pruned, kv_recent, mask = key_pruner_query_driven(key_states, query_states, self.recent_size, self.ratio)
            return kv_pruned, kv_recent, mask, value_states


class AdaptiveChunkKVCluster(SnapKVCluster):
    """
    SnapKVCluster 기반 Stage-1 압축 클래스.
    score 계산은 SnapKVCluster와 동일하고, 선택 방식만 top-k → per-kv-group seedgrow로 대체.

    보상 구조:
      Stage-1 (본 클래스): per-kv-group seedgrow
        → 8개 kv-group 각자 독립 선택 → 최대 8·B distinct 위치 커버 (trec demo 포착)
      Stage-2 (KVTreeNode shared seedgrow):
        → cross-head 합의 denoising → QA/Summarization 품질 유지
    """

    def __init__(self, window_size=32, max_capacity_prompt=64, kernel_size=7,
                 pooling='maxpool', merge=None, lookahead_size=8, layer_idx=0,
                 grow_tau=0.3, grow_max_width=8, grow_floor_mult=1.0,
                 num_key_value_groups=3, seedgrow_perhead=False, sg_agg='max',
                 sg_auto_share=False, sg_div_thresh=0.35, sg_probe_b=64,
                 num_hidden_layers=32, beta=20, beta_final=1, **kwargs):
        super().__init__(
            window_size=window_size,
            max_capacity_prompt=max_capacity_prompt,
            kernel_size=kernel_size,
            pooling=pooling,
            merge=merge,
            lookahead_size=lookahead_size,
            layer_idx=layer_idx,
        )
        self.grow_tau = grow_tau
        self.grow_max_width = grow_max_width
        self.grow_floor_mult = grow_floor_mult
        self.num_key_value_groups = max(1, num_key_value_groups)
        # pyramid per-layer budget (Stage-1): beta_final 로 depth별 예산 재분배(mean-preserving)
        self.num_hidden_layers = max(1, int(num_hidden_layers))
        self.beta              = max(1, int(beta))
        self.beta_final        = max(1, int(beta_final))
        # get_graph_seedgrow_v2_indices 와 동일한 선택 knob
        self.seedgrow_perhead = seedgrow_perhead   # True=per-kv-group, False=shared(기본)
        self.sg_agg           = sg_agg             # cross-head 집계 'max'|'mean'
        self.sg_auto_share    = sg_auto_share      # spread 기반 shared↔per-head 자동
        self.sg_div_thresh    = sg_div_thresh      # auto_share 임계
        self.sg_probe_b       = sg_probe_b         # spread probe top-k (캐시 예산과 분리, budget-invariant)

    def _pyramid_max_cap(self):
        """pyramid per-layer max_capacity_prompt (PyramidKV 공식, beta_final 기준).
           평균 = self.max_capacity_prompt, 총합 = max_cap·N (mean-preserving).
           얕은 레이어↑(넓게)·깊은 레이어↓(집중). beta_final=1 또는 N≤1 → 상수(균일)."""
        B    = self.max_capacity_prompt - self.window_size
        N    = self.num_hidden_layers
        beta = self.beta_final
        if beta <= 1 or N <= 1:
            return self.max_capacity_prompt
        min_num = max(1, int(B // beta))
        max_num = max(min_num, int(2 * B - B // beta))       # B 초과 가능(얕은 레이어)
        steps   = (max_num - min_num) / (N - 1)              # float: 레이어 평균 = B
        budget  = int(max(min_num, round(max_num - self.layer_idx * steps)))
        return budget + self.window_size

    def _pergroup_select(self, attn_cache, B, G):
        """attn_cache [bsz, qh, L] → per-kv-group seedgrow → [bsz, qh, B] indices"""
        import numpy as np
        bsz, qh, L = attn_cache.shape
        kvh = max(1, qh // G) if (G > 1 and qh % G == 0) else qh

        if G > 1 and qh % G == 0:
            scores_kv = attn_cache.view(bsz, kvh, G, L).mean(dim=2)  # [bsz, kvh, L]
        else:
            scores_kv = attn_cache

        sc_np = scores_kv.detach().float().cpu().numpy()
        idx_kv = np.zeros((bsz, kvh, B), dtype=np.int64)

        for b in range(bsz):
            for k in range(kvh):
                idx = _seedgrow_select(sc_np[b, k], B,
                                       tau=self.grow_tau,
                                       W=self.grow_max_width,
                                       floor_mult=self.grow_floor_mult)
                if len(idx) < B:                          # top-k 보완
                    already = set(idx.tolist())
                    extra = [i for i in np.argsort(-sc_np[b, k]) if i not in already]
                    idx = np.sort(np.concatenate(
                        [idx, np.array(extra[:B - len(idx)], dtype=np.int64)]))
                idx_kv[b, k] = idx[:B]

        idx_kv_t = torch.as_tensor(idx_kv, device=attn_cache.device, dtype=torch.long)
        if G > 1 and qh % G == 0:
            idx_qh = idx_kv_t.unsqueeze(2).expand(-1, -1, G, -1).reshape(bsz, qh, B)
        else:
            idx_qh = idx_kv_t
        return idx_qh  # [bsz, qh, B]

    def _decide_share(self, score_h, B, num_kv_heads, G, L):
        """sg_auto_share 면 spread_norm(공유 헬퍼) 을 sg_div_thresh 와 비교(≤ shared, > per-head),
           아니면 seedgrow_perhead 수동. Stage-2 _decide_share 와 동일 신호."""
        if not bool(getattr(self, 'sg_auto_share', False)):
            return not bool(getattr(self, 'seedgrow_perhead', False))
        from pyramidkv.kv_cache_tree import compute_spread_norm
        spread_norm, _ = compute_spread_norm(
            score_h, num_kv_heads, G, L, self.kernel_size, self.pooling,
            getattr(self, 'sg_probe_b', 64))
        thresh = float(getattr(self, 'sg_div_thresh', 0.35))
        share  = (spread_norm <= thresh)
        if getattr(self, 'layer_idx', 0) == 0:
            print(f"[stage1 auto-share] spread_norm={spread_norm:.3f} thresh={thresh} "
                  f"→ {'shared' if share else 'per-head'}")
        return share

    def update_kv(self, key_states, query_states, value_states,
                  attention_mask, num_key_value_groups):
        import numpy as np
        bsz, num_heads, q_len, head_dim = query_states.shape
        kv_len = key_states.shape[-2]
        G = int(num_key_value_groups or self.num_key_value_groups)
        self.num_key_value_groups = G

        max_cap_l = self._pyramid_max_cap()                 # pyramid per-layer 예산 (beta_final=1→상수)
        if kv_len < max_cap_l:
            num_context = max(kv_len - self.window_size, 0)
            self.indices = (torch.arange(num_context, device=key_states.device, dtype=torch.long)
                            .view(1, 1, -1).expand(bsz, num_heads, -1).contiguous())
            return key_states, value_states

        # score 계산 (window 기반) — pooling 전 raw [bsz, qh, L]
        attn_weights = torch.matmul(
            query_states[..., -self.window_size:, :],
            key_states.transpose(2, 3)
        ) / math.sqrt(head_dim)
        mask = torch.full((self.window_size, self.window_size),
                          torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
        mask_cond = torch.arange(self.window_size, device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(self.window_size, 1), 0)
        attn_weights[:, :, -self.window_size:, -self.window_size:] += mask[None, None]
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        score_h = attn_weights[:, :, :, :-self.window_size].sum(dim=-2)     # [bsz, qh, L]

        L          = score_h.shape[-1]
        B          = min(max_cap_l - self.window_size, L)   # pyramid per-layer 예산
        try:                                                # Stage-1(lookahead) 예산 wandb 로그
            from pyramidkv.kv_cache_tree import _log_budget
            _log_budget(getattr(self, 'cur_dataset', '?'), B, self.window_size,
                        do_log=(getattr(self, 'layer_idx', 0) == 0), prefix='budget_s1', full_len=kv_len)
        except Exception:
            pass
        # 적응 예산(coverage ρ): Stage-1 score_h 로 layer 별 B_eff 계산 → Stage-2 재사용(커버리지 중복 회피)
        if bool(getattr(self, 'sg_adaptive_budget', False)):
            try:
                from pyramidkv.kv_cache_tree import compute_cover_budget, _s2_budget_set
                _tok  = score_h.max(dim=1).values[0].detach().float().cpu().numpy()  # cross-head max (bsz0)
                _beff = compute_cover_budget(_tok, B, getattr(self, 'sg_cover_rho', 0.9))
                _s2_budget_set(getattr(self, 'layer_idx', 0), _beff)
            except Exception:
                pass
        num_kv_heads = max(1, num_heads // G)
        tau        = float(self.grow_tau)
        W          = max(1, int(self.grow_max_width))
        floor_mult = float(self.grow_floor_mult)
        agg        = str(getattr(self, 'sg_agg', 'max'))
        share      = self._decide_share(score_h, B, num_kv_heads, G, L)

        if tau >= 1.0:
            # tau≥1: pooling(full kernel) → per-head top-k
            if self.pooling == 'avgpool':
                ac = F.avg_pool1d(score_h, kernel_size=self.kernel_size,
                                  padding=self.kernel_size // 2, stride=1)[..., :L]
            else:
                ac = F.max_pool1d(score_h, kernel_size=self.kernel_size,
                                  padding=self.kernel_size // 2, stride=1)[..., :L]
            idx = ac.topk(B, dim=-1).indices                               # [bsz, qh, B] per-head
        else:
            # tau<1: 작은 kernel pooling → seedgrow (shared / per-kv-group)
            sg_ks = max(1, self.kernel_size // 2)
            sg_ks = sg_ks if sg_ks % 2 == 1 else sg_ks + 1
            if self.pooling == 'avgpool':
                sp = F.avg_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
            else:
                sp = F.max_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
            if share:
                tok = (sp.max(dim=1).values if agg == 'max' else sp.mean(dim=1))  # [bsz, L]
                scn = tok.detach().float().cpu().numpy()
                idx_list = []
                for b in range(bsz):
                    ib = _seedgrow_select(scn[b], B, tau, W, floor_mult)
                    if len(ib) < B:
                        already = set(ib.tolist())
                        extra   = [i for i in np.argsort(-scn[b]) if i not in already]
                        ib      = np.sort(np.concatenate([ib, np.array(extra[:B - len(ib)], dtype=np.int64)]))
                    idx_list.append(torch.as_tensor(ib[:B], device=score_h.device, dtype=torch.long))
                idx = torch.stack(idx_list, dim=0).unsqueeze(1).expand(bsz, num_heads, -1).contiguous()
            else:
                grp = sp.view(bsz, num_kv_heads, G, L)
                scores_kv = (grp.max(dim=2).values if agg == 'max' else grp.mean(dim=2))
                sc_np = scores_kv.detach().float().cpu().numpy()
                idx_kv = np.zeros((bsz, num_kv_heads, B), dtype=np.int64)
                for b in range(bsz):
                    for k in range(num_kv_heads):
                        ih = _seedgrow_select(sc_np[b, k], B, tau, W, floor_mult)
                        if len(ih) < B:
                            already = set(ih.tolist())
                            extra   = [i for i in np.argsort(-sc_np[b, k]) if i not in already]
                            ih      = np.sort(np.concatenate([ih, np.array(extra[:B - len(ih)], dtype=np.int64)]))
                        idx_kv[b, k] = ih[:B]
                idx_kv_t = torch.as_tensor(idx_kv, device=score_h.device, dtype=torch.long)
                idx = idx_kv_t.unsqueeze(2).expand(-1, -1, G, -1).reshape(bsz, num_heads, B)

        self.indices = idx
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        k_c = key_states[:, :, :-self.window_size, :].gather(dim=2, index=idx_exp)
        v_c = value_states[:, :, :-self.window_size, :].gather(dim=2, index=idx_exp)
        key_states   = torch.cat([k_c, key_states[:, :, -self.window_size:, :]],   dim=2)
        value_states = torch.cat([v_c, value_states[:, :, -self.window_size:, :]], dim=2)
        return key_states, value_states


class H2OKVCluster():
    def __init__(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        
        # check if prefix phase
        assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        
        print(f"H2O max_capacity_prompt {self.max_capacity_prompt}")
        
        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, :, : -self.window_size].sum(dim = -2)
            # if self.pooling == 'avgpool':
            #     attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            # elif self.pooling == 'maxpool':
            #     attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            # else:
            #     raise ValueError('Pooling method not supported')
            attn_cache = attn_weights_sum
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states


class StreamingLLMKVCluster():
    def __init__(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        
        # check if prefix phase
        # assert key_states.shape[-2] == query_states.shape[-2]
        # bsz, num_heads, q_len, head_dim = query_states.shape
        bsz, num_heads, q_len, head_dim = query_states.shape
        q_len = key_states.shape[-2]
        print(f"StreamingLLM max_capacity_prompt {self.max_capacity_prompt}")
        
        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            
            indices = torch.tensor(range(self.max_capacity_prompt - self.window_size), dtype=torch.int64).to(key_states.device)
            indices = indices.unsqueeze(0).unsqueeze(0).unsqueeze(-1).repeat(bsz, num_heads, 1, head_dim)

            if self.merge is not None:
                key_states, value_states = merge_kv(key_states, value_states, indices, self.window_size, self.merge)
                return key_states, value_states

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states
 