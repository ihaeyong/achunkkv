import os
import json
import random
import argparse

import numpy as np
from tqdm import tqdm
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_longbench import eval as run_evaluation
import wandb
#import weave  # 1. 최상단에 임포트

# PyTorch 메모리 단편화 방지 환경변수 설정 (다른 torch 모듈 import 전에 선언)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

dataset2maxlen = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "multifieldqa_zh": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "dureader": 128,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "vcsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "lsht": 64,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32,
    "lcc": 64,
    "repobench-p": 64
}

model2prompt = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}

# model2maxlen = {
#     "Llama-2-7b-chat-hf": 3950,
#     "Llama-3-8B-Instruct": 7950,
#     "Meta-Llama-3-70B-Instruct": 7950,
#     "Meta-Llama-3-8B-Instruct-32k": 31500,
#     "Llama-2-7B-32K-Instruct": 31500,
#     "Mistral-7B-Instruct-v0.2": 31500,
#     "Mistral-7B-Instruct-v0.1": 31500,

# }

model2maxlen = {
    "llama2": 3950,
    "llama-2": 3950,

    "llama-3.": 130500, # for llama3.1 and llama3.2
    "llama-3-": 7950, # for llama3

    "mistral": 31500,
    # "qwen2.5": 31500,
    "qwen2.5": 31500,
    "vicuna": 7950
}

def set_seed(seed, deterministic=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if deterministic:
        # 재현성 강화(A): cuBLAS workspace 고정 + deterministic 알고리즘 강제.
        #   flash-attention·scatter_add 등 완전 결정론이 안 되는 op 는 warn_only 로 경고만(크래시 방지).
        #   run-to-run 분산(trec ±4 등)의 주원인인 비결정 reduction 을 줄여 방법 비교를 신뢰 가능하게.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:
            print(f"[deterministic] use_deterministic_algorithms 설정 실패(무시): {e}")

NO_CHAT_TEMPLATE = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def build_chat(prompt):
        prompt = f"[INST] {prompt} [/INST]"
        return prompt

# def build_prompt(prompt, dataset):
    
#     SYSTEM_PROMPT = model2prompt[dataset]

#     prompt = f"<<SYS>>\n {SYSTEM_PROMPT} \n<</SYS>>\n\n{prompt}"
#     return prompt

def main(args):

    print("Loading data...")
    
    test_data = []
    
    prompts = []
    inputs = []
    contexts = []
    answerss = []
    lengths = []
    datasets = []
    languages = []
    all_classess = []
    _ids = []
    
    input_max_len = 0
    
    model_path = args.model_path.lower()

    
    model_max_len = 4096 # 기본값(안전장치) 설정
    for key in model2maxlen:
        if key in model_path:
            model_max_len = model2maxlen[key]
            break # 찾았으면 루프 종료
    print('model_max_len', model_max_len)

    
    output_max_len = dataset2maxlen[args.dataset]
    
    with open(args.data_file) as fp:
        for line in fp:
            example = json.loads(line)
            
            
            length = example["length"]
            if length > input_max_len: input_max_len = length
            
            template = model2prompt[args.dataset]
            prompt = template.format(**example)
            
            if "llama2" in args.model_path.lower():
                prompt = build_chat(prompt)

            # Llama-3.x ships an instruct chat template but this loop never
            # applied one, so the model answered in free prose. On the
            # short-answer F1 tasks that costs a lot of precision (Llama-3.1-8B
            # averaged 585 chars on qasper against ~84 chars of gold). Opt in
            # with --use_chat_template. The wrap happens AFTER middle-truncation,
            # further down next to the tokenizer call -- not here.

            # else:
            if "qwen2.5" in args.model_path.lower():
                messages = [
                    # {"role": "system", "content": "You are a pirate chatbot who always responds in pirate speak!"},
                    {"role": "user", "content": prompt},
                ]

                prompt = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                
            example["prompt"] = prompt
                
            test_data.append(example)
        
    print(f"Max Length is {input_max_len}")
        
    if args.max_num_examples and len(test_data) > args.max_num_examples:
        if args.sample_method == "random":
            test_data = random.sample(test_data, args.max_num_examples)
        elif args.sample_method == "topk":
            test_data = test_data[:args.max_num_examples]
    
    
    for example in test_data:
        
        prompts.append(example["prompt"])
        inputs.append(example["input"])
        contexts.append(example["context"])
        answerss.append(example["answers"])
        lengths.append(example["length"])
        datasets.append(example["dataset"])
        languages.append(example["language"])
        all_classess.append(example["all_classes"])
        _ids.append(example["_id"])

    print("Finish loading model and tokenizer")
    
    #model_name = model_path.split("/")[-1]
    save_path = os.path.join(args.results_dir, args.dataset)
    os.makedirs(save_path, exist_ok=True)
    fout = open(os.path.join(save_path, f"{args.method}.json"), "w")

    # Wrap this dataset's prompts in the model's chat template? Few-shot and
    # code datasets keep the raw prompt -- their prompt *is* the demonstration
    # format, and a chat turn breaks it (same exclusion list as LongBench).
    chat_wrapped = bool(getattr(args, "use_chat_template", False)) and args.dataset not in NO_CHAT_TEMPLATE
    print(f"[prompt] chat_wrapped={chat_wrapped} dataset={args.dataset}")

    for i in tqdm(range(0, len(prompts), args.eval_batch_size)):

        # 현재 배치(Batch) 번호 계산
        batch_num = (i // args.eval_batch_size) + 1
        
        # 🌟 구분선과 이모지를 추가하여 눈에 띄게 출력
        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"🎯 [RUNNING] Dataset: {dataset} ({idx}/{len(args.datasets)})")
        tqdm.write(f"📦 Max Capacity: {args.max_capacity_prompts} | Current Batch: {batch_num}")
        tqdm.write(f"{'='*60}")

        batch_prompts = prompts[i:i+args.eval_batch_size]
        batch_inputs = inputs[i:i+args.eval_batch_size]
        batch_contexts = contexts[i:i+args.eval_batch_size]
        batch_answerss = answerss[i:i+args.eval_batch_size]
        batch_lengths = lengths[i:i+args.eval_batch_size]
        
        batch_datasets = datasets[i:i+args.eval_batch_size]
        batch_languages = languages[i:i+args.eval_batch_size]
        batch_all_classess = all_classess[i:i+args.eval_batch_size]
        batch__ids = _ids[i:i+args.eval_batch_size]
        
        tokenized_prompts = tokenizer(batch_prompts, padding="longest", return_tensors="pt", add_special_tokens=True).to('cuda')
        batch_input_ids = tokenized_prompts.input_ids
        attention_mask = tokenized_prompts.attention_mask

        prompt = batch_prompts[0]
        truncated = False
        if len(batch_input_ids[0]) > model_max_len:
            half = int(model_max_len/2)
            prompt = tokenizer.decode(batch_input_ids[0][:half], skip_special_tokens=True)+tokenizer.decode(batch_input_ids[0][-half:], skip_special_tokens=True)
            truncated = True

        # Chat wrap goes here, after middle-truncation, matching upstream
        # KVCache-Factory (Zefan-Cai/KVCache-Factory commit 78559790, issue #46)
        # and LongBench's own pred.py. Wrapping before truncation would let the
        # skip_special_tokens decode above shred the template.
        # add_special_tokens=False: the template already emits <|begin_of_text|>,
        # and letting the tokenizer add another gives a duplicate BOS.
        if chat_wrapped:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
            tokenized_prompts = tokenizer(prompt, padding="longest", return_tensors="pt", add_special_tokens=False).to('cuda')
            batch_input_ids = tokenized_prompts.input_ids
            attention_mask = tokenized_prompts.attention_mask
        elif truncated:
            tokenized_prompts = tokenizer(prompt, padding="longest", return_tensors="pt", add_special_tokens=True).to('cuda')
            batch_input_ids = tokenized_prompts.input_ids
            attention_mask = tokenized_prompts.attention_mask

        # # default to True
        # if args.method == "DynamicKV":
        #     args.output_attentions = True
        # else:
        #     args.output_attentions=False

        if args.max_capacity_prompts != -1:
            max_capacity_prompts = args.max_capacity_prompts
        elif args.max_capacity_prompts_ratio != -1:
            max_capacity_prompts = round(batch_input_ids.shape[1] * args.max_capacity_prompts_ratio)
        
        
        if args.method != "FullKV":

            kernel_sizes = 7
            pooling = "maxpool"
            ratio = args.pruning_ratio
            recent_size = args.recent_size

            if args.method.lower() in ["snapkv"]:

                model.config.tokenizer = tokenizer
                model.config.kernel_sizes = kernel_sizes
                model.config.pooling = pooling
                lookahead_size = args.max_lookahead_size
                model.config.lookahead_size = lookahead_size

                all_query = args.all_query
                lookahead_method = args.lookahead_method
                window_sizes = args.lookahead_window_size
                stage2_window_sizes = args.stage2_window_size
                lookahead_max_capacity_prompts = args.lookahead_max_capacity_prompts
                model.config.all_query = args.all_query

                # window_sizes =0
                model.config.lookahead_method = lookahead_method
                model.config.window_sizes = window_sizes
                model.config.stage2_window_sizes = stage2_window_sizes
                model.config.max_capacity_prompts = max_capacity_prompts
                model.config.lookahead_max_capacity_prompts = lookahead_max_capacity_prompts

            elif args.method.lower() in ["pyramidkv","h2o","cam", "l2norm", "adakv", "headkv", "think"]:
                window_sizes = 8

            elif args.method.lower() in ["streamingllm"]:
                window_sizes = max_capacity_prompts - 4

            elif args.method.lower() in ["laq"]:
                model.config.tokenizer = tokenizer
                model.config.kernel_sizes = kernel_sizes
                model.config.pooling = pooling
                lookahead_size = args.max_lookahead_size
                model.config.lookahead_size = lookahead_size

                all_query = args.all_query
                lookahead_method = args.lookahead_method
                window_sizes = args.lookahead_window_size
                stage2_window_sizes = args.stage2_window_size
                lookahead_max_capacity_prompts = args.lookahead_max_capacity_prompts
                model.config.all_query = args.all_query
                # window_sizes =0
                model.config.lookahead_method = lookahead_method
                model.config.window_sizes = window_sizes
                model.config.stage2_window_sizes = stage2_window_sizes
                model.config.max_capacity_prompts = max_capacity_prompts
                model.config.lookahead_max_capacity_prompts = lookahead_max_capacity_prompts
                # Stage1/Stage2 backbone 실험용 (미지정 시 폴백)
                model.config.first_method = args.first_method
                model.config.second_method = args.second_method
                model.config.first_beta = args.first_beta
                model.config.second_beta = args.second_beta
                model.config.adaptive_gamma = args.adaptive_gamma
                model.config.head_agg = args.head_agg
                model.config.budget_mode = args.budget_mode
                model.config.budget_mix = args.budget_mix

            elif args.method.lower() in ["laqtree"]:

                from pyramidkv.kv_cache_tree import AutonomousLookaheadTreeKVCache

                model.config.tokenizer = tokenizer
                model.config.kernel_sizes = kernel_sizes
                model.config.pooling = pooling
                lookahead_size = args.max_lookahead_size
                model.config.lookahead_size = lookahead_size

                all_query = args.all_query
                lookahead_method = args.lookahead_method
                window_sizes = args.lookahead_window_size
                stage2_window_sizes = args.stage2_window_size
                lookahead_max_capacity_prompts = args.lookahead_max_capacity_prompts
                model.config.all_query = args.all_query
                # window_sizes =0
                model.config.lookahead_method = lookahead_method
                model.config.window_sizes = window_sizes
                model.config.stage2_window_sizes = stage2_window_sizes
                model.config.max_capacity_prompts = max_capacity_prompts
                model.config.lookahead_max_capacity_prompts = lookahead_max_capacity_prompts

                overlap_threshold = args.overlap_threshold
                model.config.overlap_threshold = overlap_threshold

                model.config.max_radius = args.max_radius
                model.config.consensus_weight = args.consensus_weight
                model.config.pyramid_beta = args.pyramid_beta
                model.config.pyramid_beta_final = args.pyramid_beta_final
                model.config.grow_tau = args.grow_tau
                model.config.grow_max_width = args.grow_max_width
                model.config.grow_floor_mult = args.grow_floor_mult
                model.config.seedgrow_perhead = args.seedgrow_perhead   # Stage-1 AdaptiveChunkKVCluster
                model.config.sg_agg = args.sg_agg
                model.config.sg_auto_share = args.sg_auto_share
                model.config.sg_div_thresh = args.sg_div_thresh
                model.config.sg_probe_b = args.sg_probe_b
                model.config.sg_adaptive_budget = args.sg_adaptive_budget   # Stage-1 이 B_eff 계산해 Stage-2 전달
                model.config.sg_cover_rho = args.sg_cover_rho
                model.config.consensus_mode = args.consensus_mode
                model.config.consensus_w_lo = args.consensus_w_lo
                model.config.consensus_w_hi = args.consensus_w_hi
                model.config.consensus_gamma = args.consensus_gamma
                # Stage-1 누적 consensus 로 beta_final adaptive 추정 (v8)
                model.config.adaptive_beta_final = args.adaptive_beta_final
                model.config.beta_final_probe = args.beta_final_probe
                model.config.beta_final_stat = args.beta_final_stat
                model.config.beta_final_min = args.beta_final_min
                model.config.beta_final_lo = args.beta_final_lo
                model.config.beta_final_hi = args.beta_final_hi
                model.config._cur_dataset = args.dataset           # 로그에 dataset 표기 (calibration 진단)
                # Consensus-Adaptive KV Budget (총 budget, 평균 보존)
                model.config.bf_rho = args.bf_rho
                model.config.bf_map = args.bf_map
                model.config.bf_tau = args.bf_tau
                # adaptive chunk size (retrieval)
                model.config.adaptive_chunk = args.adaptive_chunk
                model.config.chunk_min = args.chunk_min
                model.config.chunk_max = args.chunk_max
                model.config.chunk_gamma = args.chunk_gamma
                model.config.bf_mu = args.bf_mu
                model.config.bf_sigma = args.bf_sigma
                model.config._bf_calib_path = args.bf_calib_path or os.path.join(args.save_dir, 'bf_calib.json')

                #if batch_num == 1:
                print('AutonomousLookaheadTreeKVCache.......')
                tree_kv_layers = []
                for l in range(model.config.num_hidden_layers):
                    tree_kv = AutonomousLookaheadTreeKVCache(
                        window_size=stage2_window_sizes,
                        lookahead_size=lookahead_size,
                        max_capacity_prompt=max_capacity_prompts,
                        kernel_size=7,
                        max_radius=args.max_radius,
                        consensus_weight=args.consensus_weight,
                        layer_idx=l,
                        num_hidden_layers=model.config.num_hidden_layers,
                        beta=args.pyramid_beta,
                        beta_final=args.pyramid_beta_final,
                        consensus_mode=args.consensus_mode,
                        consensus_w_lo=args.consensus_w_lo,
                        consensus_w_hi=args.consensus_w_hi,
                        consensus_gamma=args.consensus_gamma,
                        graph_method=args.graph_method,
                        xlayer_alpha=args.xlayer_vote_alpha,
                        retrieval_chunk_size=args.retrieval_chunk_size,
                    )
                    tree_kv.grow_tau = args.grow_tau              # seedgrow 파라미터
                    tree_kv.grow_max_width = args.grow_max_width
                    tree_kv.grow_floor_mult = args.grow_floor_mult
                    tree_kv.seedgrow_perhead = args.seedgrow_perhead
                    tree_kv.sg_agg = args.sg_agg                  # seedgrow_v2 cross-head 집계 (max|mean)
                    tree_kv.sg_adaptive_w = args.sg_adaptive_w    # seedgrow_v2 adaptive-W on/off
                    tree_kv.sg_adaptive_budget = args.sg_adaptive_budget  # 적응 예산(coverage ρ) → realized ≤ cap
                    tree_kv.sg_cover_rho = args.sg_cover_rho              # 적응 예산 커버리지 비율 ρ
                    tree_kv.sg_auto_share = args.sg_auto_share    # spread 기반 shared↔per-head 자동 전환
                    tree_kv.sg_div_thresh = args.sg_div_thresh    # auto_share 임계
                    tree_kv.sg_probe_b = args.sg_probe_b          # spread probe top-k (budget-invariant)
                    tree_kv.sg_spread_log_min_len = args.sg_spread_log_min_len  # bf_spread 표본 정합 하한
                    tree_kv.sg_layer_relative = args.sg_layer_relative  # layer-relative 라우팅
                    tree_kv.sg_rel_thresh = args.sg_rel_thresh          # residual 임계
                    tree_kv.spread_baseline_path = (args.spread_baseline_path or None)  # per-layer baseline JSON
                    tree_kv.sg_diversity_ratio = args.sg_diversity_ratio
                    tree_kv.cur_dataset = args.dataset            # seedgrow wandb 로그 dataset 표기
                    tree_kv_layers.append(tree_kv)
                model.tree_kv_managers = tree_kv_layers


            if args.method.lower() =='headkv':
                with open(args.head_path, 'r') as file:
                    head_list = json.loads(file.readline())
                head_score_list = [np.mean(l[1]) for l in head_list.items()]
                head_score_list = torch.tensor(head_score_list / sum(head_score_list))
                total_attention = head_score_list.reshape(model.config.num_hidden_layers, model.config.num_attention_heads)
                total_pool_capacity = (args.max_capacity_prompts // args.head_beta) * model.config.num_hidden_layers * model.config.num_attention_heads
                min_num = (args.max_capacity_prompts - args.max_capacity_prompts // args.head_beta)
                head_capacity = torch.round(total_attention * total_pool_capacity + min_num).int()
                model.model.config.head_capacity = head_capacity


            layers = len(model.model.layers)
            # check if window_sizes is a list
            if not isinstance(window_sizes, list):
                window_sizes = [window_sizes] * layers
            if not isinstance(max_capacity_prompts, list):
                max_capacity_prompts = [max_capacity_prompts] * layers
            if not isinstance(kernel_sizes, list):
                kernel_sizes = [kernel_sizes] * layers
            if not isinstance(ratio, list):
                ratio = [ratio] * layers
            if not isinstance(recent_size, list):
                recent_size = [recent_size] * layers

            if not isinstance(lookahead_size, list):
                lookahead_size = [lookahead_size] * layers
            if not isinstance(all_query, list):
                all_query = [all_query] * layers

            if not isinstance(lookahead_method, list):
                lookahead_method = [lookahead_method] * layers


            if args.method.lower() in ["laqtree"]:
                if not isinstance(overlap_threshold, list):
                    overlap_threshold = [overlap_threshold] * layers


            for i in range(layers):
                model.model.layers[i].self_attn.config.window_size = window_sizes[i]
                model.model.layers[i].self_attn.config.max_capacity_prompt = max_capacity_prompts[i]
                model.model.layers[i].self_attn.config.kernel_size = kernel_sizes[i]
                model.model.layers[i].self_attn.config.pooling = pooling
                model.model.layers[i].self_attn.config.merge = args.merge
                model.model.layers[i].self_attn.config.floor = args.floor
                model.model.layers[i].self_attn.config.ratio = ratio[i]
                model.model.layers[i].self_attn.config.recent_size = recent_size[i]
                model.model.layers[i].self_attn.config.lookahead_size = lookahead_size[i]
                model.model.layers[i].self_attn.config.all_query = all_query[i]
                model.model.layers[i].self_attn.config.lookahead_method = lookahead_method[i]
                
                if args.method.lower() in ["laqtree"]:
                    model.model.layers[i].self_attn.config.overlap_threshold = overlap_threshold[i]

        context_length = batch_input_ids.shape[-1]
        if args.quant_method == None:
            # start_time = time.time()
            output = model.generate(
                **tokenized_prompts,
                output_attentions = args.output_attentions,
                max_new_tokens=output_max_len,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                eos_token_id=[tokenizer.eos_token_id]
            )
            # end_time = time.time()
            # print('case_time:', end_time - start_time)

        else:
            output = model.generate(
                **tokenized_prompts,
                output_attentions = args.output_attentions,
                max_new_tokens=output_max_len,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                eos_token_id=[tokenizer.eos_token_id],
                cache_implementation="quantized", 
                cache_config={"nbits": args.nbits, "backend": "HQQ","device":"cuda","residual_length":output_max_len,"axis_key":1,"q_group_size":64},
            )

        batch_outputs = tokenizer.batch_decode([output[0][context_length:]], skip_special_tokens=True)
        
        # print(f"debbug batch_outputs {batch_outputs}")
        
        batch_generations = batch_outputs

        torch.cuda.empty_cache()

        for j in range(args.eval_batch_size):
            
            example = {}
            example["prompt"] = batch_prompts[j]
            example["input"] = batch_inputs[j]
            example["context"] = batch_contexts[j]
            example["answers"] = batch_answerss[j]
            example["pred"] = batch_generations[j]
            example["length"] = batch_lengths[j]
            
            example["dataset"] = batch_datasets[j]
            example["language"] = batch_languages[j]
            example["all_classes"] = batch_all_classess[j]
            example["_id"] = batch__ids[j]

            # print(f'{batch_generations[j]}')
            fout.write(json.dumps(example) + "\n")

def generate_exp_name(args):
    """
    args 파라미터를 기반으로 고유한 실험 이름(exp_name)을 생성합니다.
    """
    parts = []

    # 1. 모델 이름 추출
    if args.model_name:
        model_id = args.model_name.strip("/").split("/")[-1]
    elif args.model_path:
        model_id = args.model_path.strip("/").split("/")[-1]
    else:
        model_id = "unknown_model"
    parts.append(model_id)

    # 2. 적용 기법 (Method)
    method = args.method if args.method else "Base"
    parts.append(method)

    # 3. 최대 캐시 용량 (Capacity)
    if args.max_capacity_prompts_ratio != -1:
        parts.append(f"capRatio{args.max_capacity_prompts_ratio}")
    else:
        parts.append(f"cap{args.max_capacity_prompts}")

    # 4. Method-specific 하이퍼파라미터
    method_lower = method.lower()
    if method_lower != "fullkv":
        # LAQ 전용 파라미터
        if method_lower in ["laq"]:
            parts.append(f"base-{args.lookahead_method}")
            parts.append(f"laqSize{args.max_lookahead_size}")
            parts.append(f"W{args.lookahead_window_size}")
            parts.append(f"S2W{args.stage2_window_size}")

        elif method_lower in ["laqtree"]:
            parts.append(f"base-{args.lookahead_method}")
            parts.append(f"laqSize{args.max_lookahead_size}")
            parts.append(f"W{args.lookahead_window_size}")
            parts.append(f"S2W{args.stage2_window_size}")

            parts.append(f"OLap{args.overlap_threshold}")
            parts.append(f"MxR{args.max_radius}")
        else:
            # 기타 SnapKV 등에서 쓰는 일반 파라미터
            if hasattr(args, 'window_size') and args.window_size != 0:
                parts.append(f"W{args.window_size}")
            if hasattr(args, 'recent_size') and args.recent_size != 32:
                parts.append(f"R{args.recent_size}")
        
        # 병합 기법
        if args.merge:
            parts.append(f"merge-{args.merge}")
        
        # 특정 기법들의 고유 파라미터
        if method_lower == "adakv":
            parts.append(f"floor{args.floor}")
        elif method_lower == "headkv":
            parts.append(f"hb{args.head_beta}")
        elif method_lower == "think":
            parts.append(f"prune{args.pruning_ratio}")

    # 5. 양자화 설정 (Quantization)
    if args.quant_method:
        parts.append(f"{args.quant_method}{args.nbits}b")

    # 6. Seed (여러 시드로 실험할 경우 구분)
    parts.append(f"seed{args.seed}")

    return "_".join(parts)
    
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument("--use_chat_template", action="store_true", default=False,
                        help="Apply the model's chat template to the prompt (Llama-3 etc.). "
                             "Skipped for the few-shot/code datasets, per LongBench pred.py. "
                             "Off by default so earlier runs stay reproducible.")
    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument("--deterministic", action="store_true", default=False,
                        help="재현성 강화(A): CUBLAS_WORKSPACE_CONFIG + use_deterministic_algorithms(warn_only). "
                             "run-to-run 분산(trec ±4)을 줄여 방법 비교를 신뢰 가능하게. 약간 느려질 수 있음")
    parser.add_argument("--unique_run", action="store_true", default=False,
                        help="결과 보존(C): 결과 디렉토리가 이미 있으면(재실행) 타임스탬프 접미사를 붙여 "
                             "이전 metrics.json 을 덮어쓰지 않음. 첫 실행은 깨끗한 exp_name 디렉토리 유지")
    parser.add_argument("--task_cap_json", type=str, default="",
                        help="task-type 기반 cap 재분배 JSON {task: cap}. dataset 마다 cap override. "
                             "mean-preserving(평균=base cap)으로 생성하면 총 예산이 baseline 과 동일 → 공정 비교. "
                             "미지정 시 uniform")
    parser.add_argument("--base_dir", type=str, default="")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--data_file", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="")

    parser.add_argument("--model_name", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--model_path", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--use_fast_tokenizer", type=bool, default=True, help="")
    parser.add_argument("--output_attentions", type=bool, default=False, help="")
    
    parser.add_argument("--max_num_examples", type=int, default=None, help="maximum number of examples to evaluate per task.")
    parser.add_argument("--sample_method", type=str, default="topk", choices=["random", "topk"], help="how to sample the examples.")
    
    parser.add_argument("--max_new_tokens", type=int, default=None, help="")
    
    parser.add_argument("--eval_batch_size", type=int, default=1, help="batch size for evaluation.")
    
    parser.add_argument("--use_cache", type=bool, default=True, help="")
    parser.add_argument("--attn_implementation", type=str,  default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--method", type=str,  default=None)
    parser.add_argument("--quant_method",type=str,default=None,choices=["kivi","kvquant"])
    parser.add_argument("--nbits", type=int, default=8, help="")
    parser.add_argument("--max_capacity_prompts", type=int, default=512, help="")
    parser.add_argument("--max_capacity_prompts_ratio", type=float, default=-1, help="")
    parser.add_argument("--steps", type=int, default=-1, help="maximum number of examples to evaluate per task.")
    parser.add_argument("--merge", type=str, default=None, help="kv merge method(look-m)")
    parser.add_argument('--floor', type=float, default=0.2, help='hyper-parameter used in AdaKV')
    parser.add_argument('--head_path', type=str, default='./data/heads_score/Meta-Llama-3-8B-Instruct_retrieval_reasoning_heads.json', help='Path to head score (HeadKV)')
    parser.add_argument('--head_beta', type=float, default=1.01, help='hyper-parameter used on HeadKV')
    parser.add_argument("--recent_size", type=int, default=32, help="")
    parser.add_argument("--pruning_ratio", type=float, default=0.4, help="pruning ratio of Key Cache")
    parser.add_argument("--lookahead_max_capacity_prompts", type=int, default=512, help="")
    parser.add_argument("--lookahead_method", type=str, default='snapkv')
    parser.add_argument("--max_lookahead_size", type=int, default=8)
    parser.add_argument("--lookahead_window_size", type=int, default=32)
    parser.add_argument("--stage2_window_size", type=int, default=8)
    parser.add_argument("--all_query", type=int, default=0)
    parser.add_argument("--datasets", type=str, nargs='+', choices=[
        "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", 
        "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum", 
        "passage_count", "passage_retrieval_en", "lcc", "repobench-p"
        ], help="List of datasets to choose from")


    parser.add_argument(
        "--use_chat_format", 
        action="store_true", 
        help="If given, we will use the chat format for the prompts."
    )
    parser.add_argument(
        "--chat_formatting_function", 
        type=str, 
        default="eval.templates.create_prompt_with_tulu_chat_format", 
        help="The function to use to create the chat format. This function will be dynamically imported. Please see examples in `eval/templates.py`."
    )

    parser.add_argument('--longbench_e', action='store_true', help="Evaluate on LongBench-E")

    parser.add_argument("--overlap_threshold", type=float, default=0.85)

    # max_radius
    parser.add_argument("--max_radius", type=int, default=5)
    parser.add_argument("--consensus_weight", type=float, default=0.3,
                        help="v7 cross-head consensus weight (0.0=pure Q×K, 0.5=half)")
    parser.add_argument("--pyramid_beta", type=float, default=20,
                        help="PyramidKV beta: controls pyramid steepness (소수점 가능). "
                             "Higher beta → last layer keeps fewer tokens. "
                             "Recommended sweep: 2 3 4 5 10 20")
    parser.add_argument("--pyramid_beta_final", type=float, default=1,
                        help="get_graph_v8_indices final-output beta (Stage-2 출력 budget pyramid). "
                             "beta_final=1 → 모든 레이어 고정 출력(= target_past_capacity, 기존 v8). "
                             "beta_final>1 → 얕은 레이어 많이/깊은 레이어 적게 출력. "
                             "Recommended sweep: 1 2 3 4 5")
    parser.add_argument("--consensus_mode", type=str, default="fixed",
                        choices=["fixed", "layer", "global_entropy", "head_entropy", "vote_gate"],
                        help="View A(consensus) vs View B(Q×K) 앙상블 가중 방식. "
                             "fixed=고정 consensus_weight, layer=레이어 스케줄, "
                             "global_entropy=vote 분포 집중도(배치 스칼라), "
                             "head_entropy=per-head 집중도(헤드 벡터), vote_gate=토큰별 gating")
    parser.add_argument("--consensus_w_lo", type=float, default=0.0,
                        help="adaptive 모드(layer/global_entropy/head_entropy) w_a 하한")
    parser.add_argument("--consensus_w_hi", type=float, default=0.5,
                        help="adaptive 모드(layer/global_entropy/head_entropy) w_a 상한")
    parser.add_argument("--consensus_gamma", type=float, default=1.0,
                        help="vote_gate 모드 게이트 곡률 (>1 → 합의 강한 토큰에 더 집중)")
    parser.add_argument("--graph_method", type=str, default="pyramid",
                        # seedgrow_v1 is the name the tree dispatcher checks for the per-head
                        # seed-grow path; plain "seedgrow" matches no branch. AChunkKV uses seedgrow_v2.
                        choices=["snapkv", "pyramid", "retrieval", "seedgrow", "seedgrow_v1", "seedgrow_v2", "seedgrow_v3"],
                        help="laqtree Stage-2 그래프 방식: snapkv(v7) / pyramid(v8) / "
                             "retrieval(고정 chunk 블록) / seedgrow(budget 내 가변 chunk: seed+density-grow) / "
                             "seedgrow_v2(per-kv-group seedgrow + adaptive-W, seedgrow_perhead 토글) / "
                             "seedgrow_v3(v2 + head-disagreement spread 로그)")
    parser.add_argument("--grow_tau", type=float, default=0.5,
                        help="seedgrow 확장 임계 비율 τ: 이웃 점수≥τ·seed 면 블록 확장. 작을수록 큰 블록, 1≈토큰단위")
    parser.add_argument("--grow_max_width", type=int, default=16,
                        help="seedgrow 한 블록 최대 폭 W (한 곳이 budget 독식 방지)")
    parser.add_argument("--grow_floor_mult", type=float, default=1.0,
                        help="seedgrow 절대 floor 배수: 이웃이 top-(floor_mult·B) 급일 때만 확장. "
                             "작을수록 mostly-1(few-shot/code 토큰단위↑), 클수록 블록↑(gap-fill)")
    parser.add_argument("--seedgrow_perhead", action="store_true", default=False,
                        help="seedgrow 헤드별 독립 선택(SnapKV 처럼 헤드마다 다른 토큰). "
                             "기본=공유(page). few-shot 분류(trec) 등 distinct coverage 필요 시 ON")
    parser.add_argument("--sg_agg", type=str, default="max", choices=["max", "mean"],
                        help="seedgrow_v2 cross-head 집계 함수 (2×2 ablation 축): "
                             "max(head peak 보존) | mean(합의 denoising). "
                             "seedgrow_perhead 와 직교: A=shared·max, B=shared·mean, C=group·max, D=group·mean")
    parser.add_argument("--sg_adaptive_w", action="store_true", default=False,
                        help="seedgrow_v2 adaptive-W(Stage-1 indices_kv spread 로 W 자동) on. "
                             "기본 off=고정 W(grow_max_width) → 2×2 ablation 시 W 변동 교란 제거")
    parser.add_argument("--sg_adaptive_budget", action="store_true", default=False,
                        help="seedgrow_v2 적응 예산: shared seedgrow 를 커버리지 ρ 기반 B_eff(≤cap)로 "
                             "선택 → realized budget ≤ cap. cap 은 상한. realized 는 budget/all/kv_mean 로 로깅.")
    parser.add_argument("--sg_cover_rho", type=float, default=0.9,
                        help="적응 예산 커버리지 비율 ρ: 상위 토큰이 attention mass 의 ρ 를 덮는 최소 개수를 "
                             "B_eff(≤cap) 로 사용. ρ↑ → 더 많은 토큰(realized↑), ρ↓ → 적음. sg_adaptive_budget 시만.")
    parser.add_argument("--sg_auto_share", action="store_true", default=False,
                        help="seedgrow_v2/v3 spread 기반 shared↔per-head 자동 전환. "
                             "spread_norm > sg_div_thresh → per-head(coverage), else shared(denoising). "
                             "trec 류(high spread)만 per-head, 나머지 shared. seedgrow_perhead 무시")
    parser.add_argument("--sg_div_thresh", type=float, default=0.35,
                        help="sg_auto_share 임계: head-disagreement spread_norm 이 이보다 크면 per-head")
    parser.add_argument("--sg_probe_b", type=int, default=64,
                        help="spread_norm 계산용 probe top-k. 캐시 예산(max_capacity_prompt)과 분리하여 "
                             "spread_norm 을 budget-invariant 하게 만든다. 작게(kvh·B≤L) 둘수록 안정. 기본 64")
    parser.add_argument("--sg_spread_log_min_len", type=int, default=0,
                        help="bf_spread 로그 표본 정합용 seq_len 하한. cap별 early-return 게이트가 "
                             "남기는 population 이 달라 곡선이 갈리므로, cap 비교 시 가장 큰 cap 값으로 "
                             "맞추면 동일 표본만 누적되어 곡선이 겹친다. 0=전부 로그(기본, 결정엔 무관)")
    parser.add_argument("--sg_layer_relative", action="store_true", default=False,
                        help="layer-relative 라우팅: residual=spread−baseline[layer] 로 shared↔per-head 결정. "
                             "depth 프로파일(baseline shape) 제거 → task-specific 초과 disagreement 만 per-head. "
                             "spread_baseline_path 로드(apply) 또는 온라인 baseline. 미준비 시 절대임계 fallback")
    parser.add_argument("--sg_rel_thresh", type=float, default=0.0,
                        help="layer-relative 임계: residual > sg_rel_thresh → per-head. 0 근처(baseline 초과 여부)")
    parser.add_argument("--spread_baseline_path", type=str, default="",
                        help="per-layer baseline JSON 경로. 지정 시 probe run 이 주기 저장, apply run(sg_layer_relative) 이 로드. "
                             "mixed grid 로 probe 한 뒤 apply 권장(2-pass)")
    parser.add_argument("--sg_diversity_ratio", type=float, default=1.0,
                        help="seedgrow score diversity α(항상 shared, GQA/tree 호환). "
                             "1.0=합의만(denoising·현재), <1.0=(1-α)·B를 position-spread로 선택(trec demo 커버↑). "
                             "QA유지+trec보완 균형점: α≈0.7 권장 시작점")
    parser.add_argument("--retrieval_chunk_size", type=int, default=8,
                        help="retrieval 의 chunk(연속 블록) 크기 C. 보존 토큰 ≈ (max_cap-window). "
                             "작을수록 token-selection 에 가깝고, 클수록 block 단위 문맥 보존↑ (예: 8/16/32)")
    # ── adaptive chunk size (retrieval, 분산도 기반) ──
    parser.add_argument("--adaptive_chunk", action="store_true", default=False,
                        help="Stage-1 분산도로 chunk 크기를 입력별 자동 결정. 집중(QA span)→큰 chunk, "
                             "분산(few-shot)→작은 chunk. probe calib(분위수) 재사용. graph_method=retrieval 전용")
    parser.add_argument("--chunk_min", type=int, default=1,
                        help="adaptive chunk 최소(분산형). 1=token-level 선택(coverage 최대, few-shot/synthetic 회복). "
                             "B 의 약수로 snap (예산 정확 사용)")
    parser.add_argument("--chunk_max", type=int, default=28,
                        help="adaptive chunk 최대(집중형). B 의 약수로 snap")
    parser.add_argument("--chunk_gamma", type=float, default=1.0,
                        help="chunk 매핑 sharpness. >1 이면 분산일수록 chunk=1(token-level)로 더 공격적으로 떨어짐(다이나믹↑). "
                             "1=선형, <1=큰 chunk 쪽")
    parser.add_argument("--xlayer_vote_alpha", type=float, default=0.0,
                        help="v8 cross-layer voting prior 세기 α: 하위 레이어 누적 cross-head consensus를 "
                             "현재 레이어 선택 score에 가산 (0=끔, 0.3~1.0 권장). structured kv-cache")
    # ── Stage-1 consensus 기반 beta_final adaptive 추정 (v8) ──
    parser.add_argument("--adaptive_beta_final", action="store_true", default=False,
                        help="Stage-1 누적 consensus(cum_vote) 분산도로 beta_final 을 입력당 자동 결정. "
                             "single-doc 류(집중)→낮은 beta_final(평탄), multi-doc 류(분산)→높은 beta_final(가파름). "
                             "--pyramid_beta_final 이 상한(최대 가파름)이 됨")
    parser.add_argument("--beta_final_stat", type=str, default="coverage",
                        choices=["coverage", "entropy", "topmass", "gini", "xlayer"],
                        help="분산도 통계: coverage(N_eff/L) | entropy(정규화 엔트로피) | topmass(1-top-B 질량) | "
                             "gini(1-Gini 분산도) | xlayer(레이어 간 top-B 불일치, pyramid 효용 직접 측정)")
    parser.add_argument("--beta_final_probe", action="store_true", default=False,
                        help="probe 모드: 모든 후보 통계를 매 샘플 로그만 찍고 beta_final 은 안 바꿈. "
                             "single-doc(qasper/narrativeqa) vs multi-doc(hotpotqa/musique) 분리되는 통계·창 확인용")
    parser.add_argument("--beta_final_min", type=float, default=1.0,
                        help="adaptive beta_final 하한 (집중일 때, 보통 1.0=평탄/snapkv류)")
    parser.add_argument("--beta_final_lo", type=float, default=None,
                        help="통계 raw→s 정규화 창의 하단 (None=stat별 기본값)")
    parser.add_argument("--beta_final_hi", type=float, default=None,
                        help="통계 raw→s 정규화 창의 상단 (None=stat별 기본값)")
    # ── Consensus-Adaptive KV Budget (총 budget, 평균 보존) ──
    parser.add_argument("--bf_rho", type=float, default=0.5,
                        help="cap_eff 스케일 범위 ρ: cap ∈ cap_base·[1-ρ, 1+ρ] (분산↑→cap↑). quantile 매핑이면 ρ 무관하게 평균=cap_base 정확 보존")
    parser.add_argument("--bf_map", type=str, default="quantile", choices=["quantile", "tanh"],
                        help="raw→cap 매핑: quantile(ECDF 백분위, 평균 정확 보존·권장) | tanh(z-score, 평균 근사 보존)")
    parser.add_argument("--bf_tau", type=float, default=1.0,
                        help="z→g tanh 온도 τ (작을수록 급격)")
    parser.add_argument("--bf_mu", type=float, default=None,
                        help="통계 전역 평균 μ 수동지정(보통 calib json 자동로드). probe 가 calib 파일 저장")
    parser.add_argument("--bf_sigma", type=float, default=None,
                        help="통계 전역 표준편차 σ 수동지정(보통 calib json 자동로드)")
    parser.add_argument("--bf_calib_path", type=str, default=None,
                        help="probe μ,σ calib json 경로 (기본: <save_dir>/bf_calib.json)")
    parser.add_argument("--first_method", type=str, default=None,
                        choices=["snapkv", "pyramidkv", "adaptive_pyramidkv", "streamingllm", "h2o"],
                        help="비-tree LAQ Stage-1 backbone (select_KV_lookahead_stage). "
                             "미지정 시 --lookahead_method 로 폴백")
    parser.add_argument("--second_method", type=str, default=None,
                        choices=["snapkv", "pyramidkv", "adaptive_pyramidkv"],
                        help="비-tree LAQ Stage-2 method (select_KV_decoding_stage, update_kv_LAQ). "
                             "미지정 시 snapkv. adaptive_pyramidkv=레이어별 집중도 기반 budget")
    parser.add_argument("--first_beta", type=float, default=None,
                        help="비-tree LAQ Stage-1 PyramidKV beta (미지정 시 기본 20)")
    parser.add_argument("--second_beta", type=float, default=None,
                        help="비-tree LAQ Stage-2 PyramidKV beta (미지정 시 기본 20)")
    parser.add_argument("--head_agg", type=str, default="perhead",
                        choices=["perhead", "group", "layer"],
                        help="adaptive_pyramidkv 토큰 선택 단위: perhead(헤드별), "
                             "group(GQA 그룹 공유), layer(전 헤드 공유)")
    parser.add_argument("--budget_mode", type=str, default="pyramid",
                        choices=["pyramid", "adaptive"],
                        help="adaptive_pyramidkv Stage-1 per-layer budget 산출: "
                             "pyramid(고정 pyramid, beta=기울기) / "
                             "adaptive(입력 집중도 기반 데이터-적응 배분, 총합 보존, beta=clip 범위)")
    parser.add_argument("--budget_mix", type=float, default=1.0,
                        help="budget_mode=adaptive 일 때 pyramid 와 혼합 비율 λ: "
                             "budget = λ·adaptive + (1−λ)·pyramid. "
                             "1=순수 adaptive, 0=순수 pyramid (총합 보존)")
    parser.add_argument("--adaptive_gamma", type=float, default=1.0,
                        help="adaptive_pyramidkv 전역 배분 sharpness: 0=균일(snapkv 동치), "
                             "1=demand 비례, >1=집중도 큰 레이어에 더 몰아줌")
    parser.add_argument("--exp_name", type=str, default="", help="prefix of the run directory name")
    parser.add_argument("--wandb", action="store_true", default=False)
    
    args = parser.parse_args()
    if args.quant_method:
        parser.error("--quant_method: quantized KV caches are not part of this release")
    if args.stage2_window_size:
        args.all_query = args.stage2_window_size + args.max_lookahead_size
    else:
        args.all_query = 0
    print(args)

    args.exp_name += generate_exp_name(args)

    model_id = args.model_path.strip("/").split("/")[-1]

    # Weights & Biases logging only with --wandb (mode='disabled' turns every wandb call into a no-op).
    wandb.init(project=f'AChunkKV_{model_id}', name=args.exp_name, config=vars(args),
               mode=None if args.wandb else 'disabled')
    # eval 지표는 데이터셋 인덱스(eval_step) 전용 x축에 고정 → 모든 기법(baseline/adaptive)이
    # generation 로그 수와 무관하게 동일 시점(1..N)에 정렬되어 출력됨
    try:
        wandb.define_metric("eval_step")
        wandb.define_metric("eval/*", step_metric="eval_step")
        wandb.define_metric("eval-avg/*", step_metric="eval_step")
        # per-layer spread 프로파일: x축=layer 인 native 연속 라인 (task=선). run 끝에 sweep 로그
        wandb.define_metric("spread_layer")
        wandb.define_metric("spread_profile/*", step_metric="spread_layer")
    except Exception:
        pass
    # retrieval 의 chunk 설정을 summary 에 기록 → runs 테이블에서 고정/adaptive chunk 비교
    try:
        if getattr(args, 'graph_method', None) == 'retrieval':
            wandb.run.summary["chunk/adaptive"] = int(getattr(args, 'adaptive_chunk', False))
            wandb.run.summary["chunk/fixed_size"] = args.retrieval_chunk_size      # 고정 모드 chunk
            wandb.run.summary["chunk/min"] = args.chunk_min                         # adaptive 범위
            wandb.run.summary["chunk/max"] = args.chunk_max
    except Exception:
        pass
    
    set_seed(args.seed, deterministic=args.deterministic)
    if args.deterministic:
        print(f"[deterministic] ON (seed={args.seed}, CUBLAS={os.environ.get('CUBLAS_WORKSPACE_CONFIG')})")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=args.use_fast_tokenizer,
        padding_side="left"
    )

    from pyramidkv.monkeypatch import replace_llama
    replace_llama(args.method.lower())
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
        use_cache=args.use_cache,
        attn_implementation=args.attn_implementation
    )

    print(model)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    model.eval()

    # 결과 저장 디렉토리 설정
    args.results_dir = os.path.join(args.save_dir, f"{args.exp_name}")
    # 결과 보존(C): unique_run 이면 재실행(디렉토리 존재) 시 타임스탬프 접미사로 이전 결과 덮어쓰기 방지
    if getattr(args, 'unique_run', False) and os.path.exists(args.results_dir):
        args.results_dir += "_" + time.strftime("%m%d_%H%M%S")
        print(f"[unique_run] 기존 결과 보존 → 새 디렉토리: {args.results_dir}")
    
    # task-type 기반 cap 재분배: JSON {task: cap} 로드 → dataset 마다 cap override.
    #   평균=base cap 유지(생성 시 mean-preserving) → 총 예산이 baseline(uniform)과 동일 → 공정 비교.
    _base_cap = args.max_capacity_prompts
    _task_caps = {}
    if getattr(args, 'task_cap_json', ''):
        try:
            import json as _json
            _task_caps = {k: int(round(v)) for k, v in _json.load(open(args.task_cap_json)).items()}
            _sel = [c for t, c in _task_caps.items() if t in args.datasets]
            print(f"[task-cap] {args.task_cap_json}: 평가 task mean cap={sum(_sel)/max(len(_sel),1):.1f} (base={_base_cap})")
        except Exception as _e:
            print(f"[task-cap] load 실패({_e}) → uniform {_base_cap}")

    for idx, dataset in enumerate(args.datasets):

        cap_t = _task_caps.get(dataset, _base_cap)              # task 별 Stage-2 cap (없으면 base)
        args.max_capacity_prompts = cap_t                       # Stage-2(decode) 만 override — Stage-1(lookahead)은 독립 유지
        print(f"Working on Stage2 cap {cap_t} (Stage1 lookahead={args.lookahead_max_capacity_prompts}) "
              f"dataset {dataset} - {idx}/{len(args.datasets)}")

        args.dataset = dataset

        args.data_file = f"data/LongBench/{args.dataset}.jsonl"

        main(args)

        run_evaluation(args=args, dataset=dataset, method=args.method)

    run_evaluation(args=args, method=args.method)

    # Consensus-Adaptive: dataset별 cap_eff(준 budget) ↔ eval 점수 wandb Table 로그
    try:
        from pyramidkv.llama_model import bf_log_summary_table
        import eval_longbench as _evl
        ds_scores = _evl._dataset_scores.get(args.method, {})
        bf_log_summary_table(dataset_scores=ds_scores, cap_base=args.max_capacity_prompts)
    except Exception as _e:
        print(f"[BF-summary] skip: {_e}")

    # per-layer spread 프로파일 native 연속 라인 플롯 (x=layer, 선=task) — finish 직전 1회 sweep
    try:
        from pyramidkv.kv_cache_tree import flush_spread_profile
        flush_spread_profile()
    except Exception as _e:
        print(f"[spread-profile] flush skip: {_e}")

    wandb.finish()