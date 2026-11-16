import os
import json
import argparse
import numpy as np
import csv
import wandb
#import weave  # 1. 최상단에 임포트

from metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--method', type=str, required=True, choices=['LAQ', 'laqtree'], help="LAQ (Lookahead-SnapKV) or laqtree (AChunkKV)")
    parser.add_argument('--longbench_e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument("--wandb", action="store_true", default=False)
    return parser.parse_args(args)

def scorer_e(dataset, predictions, answers, lengths, all_classes):
    scores = {"0-4k": [], "4-8k": [], "8k+": []}
    for (prediction, ground_truths, length) in zip(predictions, answers, lengths):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        if length < 4000:
            scores["0-4k"].append(score)
        elif length < 8000:
            scores["4-8k"].append(score)
        else:
            scores["8k+"].append(score)
    for key in scores.keys():
        scores[key] = round(100 * np.mean(scores[key]), 2)
    return scores

def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.
    for (prediction, ground_truths) in zip(predictions, answers):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        total_score += score
    return round(100 * total_score / len(predictions), 2)

# LongBench 카테고리 매핑 (Single-Doc QA / Multi-Doc QA / Summ / Few-shot / Synthetic / Code)
_dataset2category = {
    "narrativeqa":          "single_doc_qa",
    "qasper":               "single_doc_qa",
    "multifieldqa_en":      "single_doc_qa",
    "multifieldqa_zh":      "single_doc_qa",
    "hotpotqa":             "multi_doc_qa",
    "2wikimqa":             "multi_doc_qa",
    "musique":              "multi_doc_qa",
    "dureader":             "multi_doc_qa",
    "gov_report":           "summarization",
    "qmsum":                "summarization",
    "multi_news":           "summarization",
    "vcsum":                "summarization",
    "trec":                 "few_shot",
    "triviaqa":             "few_shot",
    "samsum":               "few_shot",
    "lsht":                 "few_shot",
    "passage_count":        "synthetic",
    "passage_retrieval_en": "synthetic",
    "passage_retrieval_zh": "synthetic",
    "lcc":                  "code",
    "repobench-p":          "code",
}

# 데이터셋별 eval 호출 간 누적 평균(running mean)을 유지 (method 별)
_cumulative_scores = {}
# 카테고리별 누적 점수 (method -> {category: [scores]})
_category_scores = {}
# per-dataset 점수 (method -> {dataset: score}) — cap_eff ↔ 점수 join 용
_dataset_scores = {}

def eval(args, dataset=None, method=None):
    # 인자로 받은 dataset과 method 유무에 따라 순회할 리스트를 설정합니다.
    #   dataset=None(최종 집계)일 때: 실제 실행한 args.datasets 만 채점 → 생성 안 한 task 의
    #   "No such file" 노이즈 제거. args.datasets 없으면 기존 16-task 하드코딩 폴백.
    _run_ds = getattr(args, 'datasets', None)
    dataset_list = [dataset] if dataset is not None else list(_run_ds) if _run_ds else [
        "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
        "2wikimqa", "musique", "gov_report", "qmsum", "multi_news",
        "trec", "triviaqa", "samsum", "passage_count",
        "passage_retrieval_en", "lcc", "repobench-p"
    ]
    
    method_list = [method] if method is not None else [
        "FullKV", "random", "SnapKV", "StreamingLLM", "H2O", 
        "PyramidKV", "CAM", "L2Norm", "ThinK", "LAQ", "laqtree"
    ]

    # 둘 다 None일 때 결과를 csv로 저장하기 위한 기본 포맷 초기화
    if dataset is None and method is None:
        results_list = [["dataset"]] + [[m] for m in method_list]

    # method별 평균(average) 성능 계산을 위해 점수를 모아둘 딕셔너리
    method_scores = {m: [] for m in method_list}

    for ds in dataset_list:
        if dataset is None and method is None:
            results_list[0].append(ds)
        
        for idx, m in enumerate(method_list):
            try:
                args.method = m
                args.dataset = ds
                args.eval_file = os.path.join(args.results_dir, ds, f"{m}.json")

                scores = dict()
                predictions, answers, lengths = [], [], []
                with open(args.eval_file, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            predictions.append(data["pred"])
                            answers.append(data["answers"])
                            all_classes = data["all_classes"]
                            if "length" in data:
                                lengths.append(data["length"])
                        except:
                            print("error reading line")
                            
                if args.longbench_e:
                    score = scorer_e(args.dataset, predictions, answers, lengths, all_classes)
                else:
                    score = scorer(args.dataset, predictions, answers, all_classes)
                    if args.dataset == 'qasper':
                        score_e = scorer_e(args.dataset, predictions, answers, lengths, all_classes)
                
                scores[args.dataset] = score
                method_scores[m].append(score) # 평균 계산용으로 저장

                output_dir = os.path.dirname(args.eval_file)
                
                if dataset is None and method is None:
                    results_list[idx+1].append(score)
                
                with open(os.path.join(output_dir, "metrics.json"), "w") as f:
                    json.dump(scores, f, ensure_ascii=False, indent=4)
        
                print(f"dataset {args.dataset} method {args.method} scores {scores}")

                # --- [요구사항 1] dataset!=None, method!=None 일 때 개별 데이터셋 + 누적 평균 기록 ---
                if dataset is not None and method is not None and args.wandb:
                    # 누적 평균(running mean): 지금까지 평가된 데이터셋 점수의 평균
                    _cumulative_scores.setdefault(method, []).append(score)
                    _dataset_scores.setdefault(method, {})[dataset] = score   # cap_eff join 용
                    cum     = _cumulative_scores[method]
                    cum_avg = sum(cum) / len(cum)

                    # eval_step: 평가한 데이터셋 수(1..N). 모든 기법이 같은 x축에 정렬되도록
                    #   (generation 로그 수와 무관하게 eval 곡선이 동일 시점에 출력됨)
                    log_dict = {f"eval/{dataset}": score, "eval-avg/avg": cum_avg,
                                "eval_step": len(cum)}

                    # --- 카테고리별 누적 평균: eval-avg/<category> ---
                    category = _dataset2category.get(dataset)
                    cat_avg  = None
                    if category is not None:
                        cat_scores = _category_scores.setdefault(method, {}).setdefault(category, [])
                        cat_scores.append(score)
                        cat_avg = sum(cat_scores) / len(cat_scores)
                        log_dict[f"eval-avg/{category}"] = cat_avg
                        wandb.run.summary[f"eval-avg/{category}"] = cat_avg

                    wandb.log(log_dict)
                    wandb.run.summary[f"eval/{dataset}"] = score
                    wandb.run.summary["eval-avg/avg"]    = cum_avg
                    cat_msg = f", {category}={cat_avg:.2f}" if cat_avg is not None else ""
                    print(f"  [cumulative] {len(cum)} datasets so far → eval/avg = {cum_avg:.2f}{cat_msg}")

            except Exception as e:
                # 에러 처리
                method_scores[m].append(-1)
                if dataset is None and method is None:
                    results_list[idx+1].append(-1)
                print(f"dataset {args.dataset} method {args.method} scores {None} - Error: {e}")

    # --- [요구사항 2] dataset=None, method!=None 일 때 전체 데이터셋에 대한 Avg 성능 기록 ---
    if dataset is None :
        # 에러로 인한 -1 값을 제외하고 평균 계산
        valid_scores = [s for s in method_scores[method] if s != -1]
        if valid_scores:
            avg_score = sum(valid_scores) / len(valid_scores)

            if args.wandb:
                #wandb.log({f"eval/average": avg_score})
                wandb.log({f"eval/average": avg_score, "eval_step": len(valid_scores)})
                wandb.run.summary[f"eval/average"] = avg_score
            
            print(f"Average score for {method}: {avg_score}")

    # 둘 다 None일 때는 원래대로 CSV 파일에 기록
    if dataset is None and method is None:          
        with open(os.path.join(args.results_dir, f"results.csv"), 'w', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerows(results_list)


if __name__ == '__main__':
    # Re-score a finished run: python eval_longbench.py --results_dir results/<exp_name> --method LAQ|laqtree
    args = parse_args()
    eval(args, method=args.method)
    
