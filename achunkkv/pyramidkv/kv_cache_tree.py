import torch
import torch.nn.functional as F
import math
import os
import json
import weakref

# seedgrow 블록 통계 per-dataset 누적 → wandb 로그 (granularity 분포 확인)
_SG_ACC = {}


def _sg_accumulate(dataset, mean_w, frac_w1, n_blocks, max_w, do_log):
    """seedgrow: dataset별 평균 블록폭/토큰단위비율/블록수 running 평균. do_log 일 때만 출력+wandb."""
    acc = _SG_ACC.setdefault(dataset, {})
    for k, v in [('mean_w', mean_w), ('frac_w1', frac_w1), ('n_blocks', float(n_blocks)), ('max_w', float(max_w))]:
        acc.setdefault(k, []).append(v)
    if not do_log:
        return
    n = len(acc['mean_w'])
    running = {k: (sum(vs) / len(vs)) for k, vs in acc.items()}
    means = " ".join(f"{k}={v:.2f}" for k, v in running.items())
    print(f"[seedgrow-avg] ds={dataset} n={n} | {means}")
    try:
        import wandb
        if getattr(wandb, 'run', None) is not None:
            payload = {f"bf_seedgrow/{dataset}/{k}": v for k, v in running.items()}
            payload[f"bf_seedgrow/{dataset}/n"] = float(n)
            for kk, vv in payload.items():
                wandb.run.summary[kk] = vv
            wandb.log(payload)
    except Exception:
        pass


# head-disagreement spread per-dataset 누적 → wandb (v3: shared↔per-head 전환 신호 검증용)
_SPREAD_ACC = {}
# 곡선 안정화: warmup(첫 K 샘플 로그 skip → cold-start transient 제거) + EMA(평활).
#   라우팅엔 무관(진단 로그 전용). 환경변수로 조정: SPREAD_WARMUP, SPREAD_EMA_BETA.
_SPREAD_WARMUP   = int(os.environ.get('SPREAD_WARMUP', '20'))       # 이 샘플수까지 로그 skip
_SPREAD_EMA_BETA = float(os.environ.get('SPREAD_EMA_BETA', '0.9'))  # EMA 계수(1=무한평활, 0=순간값)


def _spread_accumulate(dataset, spread_norm, spread_raw, do_log, seq_len=None):
    """dataset별 head-disagreement spread 로그. **do_log(=layer0, 샘플당 1회) 에서만 누적·로그.**
       (매 레이어 누적하면 EMA seed=전-레이어평균 vs update=layer0 불일치 → 초기 급락. layer0
        한 값으로 통일해 series 일관 → 급락 제거.)
       spread_norm 높음 → head 불일치(trec류)→per-head, 낮음 → head 합의(QA류)→shared.
       곡선 안정화: 첫 _SPREAD_WARMUP 샘플 로그 skip + EMA 평활.
       - bf_spread/<ds>/<k>      = EMA (평활 곡선, 기본 표시)
       - bf_spread/<ds>/<k>_cum  = cumulative mean (참고)
       - summary <k>             = 최종 cumulative (수렴 대표값, 비교용)"""
    if not do_log:
        return                                          # layer0 에서만 누적 → series 일관(seed=update)
    acc = _SPREAD_ACC.setdefault(dataset, {})
    cur = {'spread_norm': spread_norm, 'spread_raw': spread_raw}
    if seq_len is not None:
        cur['seq_len'] = float(seq_len)
    for k, v in cur.items():
        acc.setdefault(k, []).append(v)                 # per-sample(layer0) 누적
    s    = len(acc['spread_norm'])                       # 샘플 수
    cumu = {k: sum(acc[k]) / len(acc[k]) for k in cur}   # cumulative mean (layer0)
    ema  = acc.setdefault('_ema', {})
    for k, v in cur.items():                             # EMA (warmup 동안 cumulative 로 seed → 동일 series)
        ema[k] = cumu[k] if (s <= _SPREAD_WARMUP or k not in ema) \
                 else _SPREAD_EMA_BETA * ema[k] + (1.0 - _SPREAD_EMA_BETA) * v
    if s < _SPREAD_WARMUP:                               # warmup: 초기 transient 로그 skip
        return
    print(f"[spread-avg] ds={dataset} n_samp={s} | " +
          " ".join(f"{k}={cumu[k]:.3f}(ema {ema[k]:.3f})" for k in cur))
    try:
        import wandb
        if getattr(wandb, 'run', None) is not None:
            payload = {f"bf_spread/{dataset}/{k}": ema[k] for k in cur}              # 곡선=EMA
            payload.update({f"bf_spread/{dataset}/{k}_cum": cumu[k] for k in cur})   # 참고 cumulative
            payload[f"bf_spread/{dataset}/n"] = float(s)
            for k in cur:
                wandb.run.summary[f"bf_spread/{dataset}/{k}"] = cumu[k]              # summary=수렴 cumulative
            wandb.log(payload)
    except Exception:
        pass


# 레이어별 spread 프로파일 per-dataset 누적 → bf_spread_layer/<ds>/L<idx>.
#   스칼라 평균 외에 depth 프로파일(어느 레이어가 불일치하는지)도 task 별로 남긴다.
#   trec vs QA 프로파일 대조용. 매 레이어·샘플 누적, layer0 에서 전-레이어 running-mean summary 갱신.
_SPREAD_LAYER_ACC = {}

# per-dataset x per-layer 프로파일 로컬 미러. 누적기는 이미 채워지지만 wandb 로는
# all-task 통합본만 나가서, task 별 depth 프로파일이 버려지고 있었다.
# env LAQ_SPREAD_JSON 지정 시에만 동작(미지정이면 완전 무동작).
_SPREAD_JSON = os.environ.get("LAQ_SPREAD_JSON")


def _dump_spread_json():
    if not _SPREAD_JSON:
        return
    out = {}
    for ds, acc in _SPREAD_LAYER_ACC.items():
        prof = {str(li): (sum(v) / len(v)) for li, v in acc.items()
                if isinstance(li, int) and v}
        if prof:
            out[ds] = {"n": acc.get('_n', 0), "profile": prof}
    try:
        d = os.path.dirname(_SPREAD_JSON)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = _SPREAD_JSON + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        os.replace(tmp, _SPREAD_JSON)
    except Exception:
        pass


def _spread_layer_accumulate(dataset, layer_idx, spread_norm, do_log):
    acc = _SPREAD_LAYER_ACC.setdefault(dataset, {})
    acc.setdefault(layer_idx, []).append(spread_norm)
    if not do_log:                                          # layer0(샘플당 1회) 에서만 갱신·로그
        return
    acc['_n'] = acc.get('_n', 0) + 1
    n = acc['_n']
    _dump_spread_json()          # 누적기는 warmup 과 무관하게 유효하다
    if n < _SPREAD_WARMUP:                                  # warmup 공유
        return
    # 전 task 통합(1d): task 구분 없이 layer별 전-입력 running-mean (_SPREAD_BASELINE).
    gprof = {int(li): (s[0] / s[1]) for li, s in _SPREAD_BASELINE.items() if s[1] > 0}
    try:
        import wandb
        if getattr(wandb, 'run', None) is not None and gprof:
            # 연속 time-series: bf_spread_layerwise/L<idx> — wildcard 패널 `bf_spread_layerwise/*` 하나로 전 레이어.
            wandb.log({f"bf_spread_layerwise/L{li:02d}": v for li, v in gprof.items()})
            for li, v in gprof.items():                     # summary = 전 task 수렴 프로파일
                wandb.run.summary[f"bf_spread_layer/L{li:02d}"] = v
    except Exception:
        pass
    if n % 20 == 0 and gprof:
        keys = sorted(gprof)
        print(f"[spread-profile] all-task L{keys[0]}..L{keys[-1]}: " +
              " ".join(f"{gprof[li]:.2f}" for li in keys))


def flush_spread_profile():
    """run 종료 시 전 task 통합 per-layer 프로파일을 native 연속 라인 플롯으로 로그.
       spread_profile/all 이 x=layer(step metric spread_layer)의 연속 곡선(1선, 전 task).
       table/line_series 아니라 순수 line chart, 한 번만 sweep 해 sawtooth 없음.
       run_longbench_LAQ 가 wandb.finish() 직전에 호출."""
    try:
        import wandb
        if getattr(wandb, 'run', None) is None:
            return
        gprof = {int(li): (s[0] / s[1]) for li, s in _SPREAD_BASELINE.items() if s[1] > 0}
        for li in sorted(gprof):
            wandb.log({"spread_profile/all": gprof[li], "spread_layer": li})
        print(f"[spread-profile] flushed all-task profile ({len(gprof)} layers)")
    except Exception as e:
        print(f"[spread-profile] flush skip: {e}")


# layer-relative routing: per-layer baseline(전 입력·전 데이터셋 running-mean) → residual 로 라우팅.
#   baseline shape(depth 구조)를 빼고 task-specific 초과 disagreement 만 남김.
#   2-pass: probe(누적+저장) → apply(로드+relative). 미준비 시 절대임계 fallback.
_SPREAD_BASELINE = {}            # {layer: [sum, n]} 온라인 baseline
_SPREAD_BASELINE_LOADED = None   # {layer: mean} 파일 로드(고정) — 있으면 우선


def _spread_baseline_update(layer_idx, val):
    s = _SPREAD_BASELINE.setdefault(int(layer_idx), [0.0, 0])
    s[0] += float(val); s[1] += 1


def _spread_baseline_mean(layer_idx, min_n):
    """layer baseline mean. 로드된 고정 baseline 우선, 없으면 온라인(단 min_n 이상). 미달 None."""
    li = int(layer_idx)
    if _SPREAD_BASELINE_LOADED is not None and li in _SPREAD_BASELINE_LOADED:
        return _SPREAD_BASELINE_LOADED[li]
    s = _SPREAD_BASELINE.get(li)
    return s[0] / s[1] if (s is not None and s[1] >= min_n) else None


def _spread_baseline_save(path):
    try:
        prof = {str(li): (s[0] / s[1]) for li, s in _SPREAD_BASELINE.items() if s[1] > 0}
        with open(path, 'w') as f:
            json.dump(prof, f)
    except Exception:
        pass


def _spread_baseline_load(path):
    global _SPREAD_BASELINE_LOADED
    try:
        with open(path) as f:
            _SPREAD_BASELINE_LOADED = {int(k): float(v) for k, v in json.load(f).items()}
    except Exception:
        _SPREAD_BASELINE_LOADED = None
    return _SPREAD_BASELINE_LOADED


# 실제 사용 Stage-2 예산 로깅 → wandb. mean-preserving·task-adaptive 예산의 실제 평균 검증용.
_BUDGET_ACC = {}

# 적응 예산 B_eff 전달 저장소: Stage-1(AdaptiveChunkKVCluster)이 score_h 로 layer 별 B_eff 계산 →
#   Stage-2(seedgrow_v2)가 읽어 재사용(커버리지 중복 계산 회피). 샘플마다 _s2_budget_reset() 로 초기화.
_S2_ADAPT_BUDGET = {}


# 라우팅 통계: 입력·레이어별 shared(=adaptive chunk) vs per-head(폴백) 선택 비율 → wandb.
_ROUTE_ACC = {}


def _log_route(dataset, shared, do_log):
    """route/<ds>/shared_frac · route/all/shared_frac — spread 라우터가 adaptive chunk 로 보낸 비율.
       router 통계: task 별 shared 선택 비율."""
    acc = _ROUTE_ACC.setdefault(dataset, [])
    g   = _ROUTE_ACC.setdefault('_all', [])
    v   = 1.0 if shared else 0.0
    acc.append(v); g.append(v)
    if not do_log:
        return
    try:
        import wandb
        if getattr(wandb, 'run', None) is None:
            return
        fa = sum(acc) / len(acc); fg = sum(g) / len(g)
        wandb.run.summary[f"route/{dataset}/shared_frac"] = fa
        wandb.run.summary["route/all/shared_frac"]        = fg
        wandb.log({f"route/{dataset}/shared_frac": fa, "route/all/shared_frac": fg})
    except Exception:
        pass


def compute_cover_budget(tok_score_np, cap, rho):
    """1D 점수(cross-head max)에서 커버리지 ρ 적응 예산 B_eff 계산: 상위 토큰이 attention mass ρ
       를 덮는 최소 개수(1 ≤ B_eff ≤ cap). Stage-1/Stage-2 공용(중복 로직 제거)."""
    import numpy as np
    p = np.clip(tok_score_np, 0.0, None)
    tot = float(p.sum())
    if tot <= 0.0:
        return 1
    cs = np.cumsum(np.sort(p)[::-1]) / tot
    return int(max(1, min(int(np.searchsorted(cs, float(rho))) + 1, int(cap))))


def _s2_budget_reset():
    _S2_ADAPT_BUDGET.clear()


def _s2_budget_set(layer_idx, b_eff):
    _S2_ADAPT_BUDGET[int(layer_idx)] = int(b_eff)


def _s2_budget_get(layer_idx):
    return _S2_ADAPT_BUDGET.get(int(layer_idx))


# realized-KV 로컬 미러: wandb 없이도 task 별 실제 KV 예산을 복원할 수 있도록
# env LAQ_BUDGET_JSON 가 가리키는 경로에 budget 집계를 JSON 으로도 떨군다(미설정 시 완전 무동작).
_BUDGET_JSON = os.environ.get("LAQ_BUDGET_JSON")


def _dump_budget_json():
    if not _BUDGET_JSON:
        return
    out = {}
    for (prefix, ds), a in _BUDGET_ACC.items():
        if not a.get('kv'):
            continue
        key = "%s/%s" % (prefix, 'all' if ds == '_all' else ds)
        out[key + "/kv_mean"] = sum(a['kv']) / len(a['kv'])
        out[key + "/B_mean"]  = sum(a['B'])  / len(a['B'])
        f = a.get('full')
        if f and sum(f) > 0:
            out[key + "/compress_ratio"] = sum(a['kv']) / sum(f)
    try:
        d = os.path.dirname(_BUDGET_JSON)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = _BUDGET_JSON + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        os.replace(tmp, _BUDGET_JSON)
    except Exception:
        pass


def _log_budget(dataset, B, window, do_log, prefix="budget", full_len=None):
    """레이어 KV(선택 B + recent window) running-mean 을 per-task·전체로 wandb 로깅.
       prefix='budget'=Stage-2(decode), 'budget_s1'=Stage-1(lookahead pool).
       - <prefix>/<ds>/kv_mean : 그 task 평균 레이어 KV (pyramid·L클램프 반영 실측)
       - <prefix>/all/kv_mean  : 전 task 평균 KV → mean-preserving(=baseline cap) 검증
       - <prefix>/avg          : 전 task 평균 realized 예산(선택분 B, window 제외) → 적응 예산 핵심 수치
       - <prefix>/compress_ratio : 평균 압축률 = Σ유지KV / Σ원본컨텍스트 (full_len 전달 시). 낮을수록 압축↑."""
    kv  = int(B) + int(window)
    acc = _BUDGET_ACC.setdefault((prefix, dataset), {'B': [], 'kv': [], 'full': []})
    g   = _BUDGET_ACC.setdefault((prefix, '_all'), {'B': [], 'kv': [], 'full': []})
    acc['B'].append(B); acc['kv'].append(kv); g['B'].append(B); g['kv'].append(kv)
    if full_len:                                   # 원본 컨텍스트 길이(압축률 분모)
        acc.setdefault('full', []).append(int(full_len)); g.setdefault('full', []).append(int(full_len))
    if not do_log:
        return
    _dump_budget_json()
    try:
        import wandb
        if getattr(wandb, 'run', None) is None:
            return
        km  = sum(acc['kv']) / len(acc['kv'])
        bm  = sum(acc['B'])  / len(acc['B'])
        gkm = sum(g['kv'])   / len(g['kv'])
        gbm = sum(g['B'])    / len(g['B'])
        log = {f"{prefix}/{dataset}/kv_mean": km, f"{prefix}/all/kv_mean": gkm, f"{prefix}/avg": gbm}
        wandb.run.summary[f"{prefix}/{dataset}/kv_mean"] = km    # 이 task 평균 레이어 KV
        wandb.run.summary[f"{prefix}/{dataset}/B_mean"]  = bm    # 이 task 평균 선택분(window 제외)
        wandb.run.summary[f"{prefix}/all/kv_mean"]       = gkm   # 전 task 평균 KV(= baseline cap 이면 mean-preserving)
        wandb.run.summary[f"{prefix}/all/B_mean"]        = gbm   # 전 task 평균 선택분
        wandb.run.summary[f"{prefix}/avg"]               = gbm   # ★ 전 task 평균 realized 예산(선택분)
        gf = g.get('full', [])
        if gf and sum(gf) > 0:                                  # ★ 평균 압축률 = Σ유지KV / Σ원본 (낮을수록 압축↑)
            gcr = sum(g['kv']) / sum(gf)
            wandb.run.summary[f"{prefix}/compress_ratio"] = gcr
            log[f"{prefix}/compress_ratio"] = gcr
            af = acc.get('full', [])
            if af and sum(af) > 0:
                wandb.run.summary[f"{prefix}/{dataset}/compress_ratio"] = sum(acc['kv']) / sum(af)
        wandb.log(log)
    except Exception:
        pass


# 선택 비교 분석용 attention 덤프 (env SELECT_DUMP_DIR 지정 시에만). per-head top-k vs shared 대조.
_DUMP_N = {'n': 0}


def _maybe_dump_score(dataset, layer_idx, score_h, B, kernel_size, pooling, sg_probe_b):
    d = os.environ.get('SELECT_DUMP_DIR')
    if not d:
        return
    limit = int(os.environ.get('SELECT_DUMP_LIMIT', '56'))                    # 기본 ~2샘플×28층
    if _DUMP_N['n'] >= limit:
        return
    try:
        import numpy as np
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, f"{dataset}_L{int(layer_idx):02d}_{_DUMP_N['n']:03d}.npz"),
                 score_h=score_h[0].detach().float().cpu().numpy(),           # [qh, L]
                 B=int(B), kernel_size=int(kernel_size), pooling=str(pooling),
                 sg_probe_b=int(sg_probe_b), layer_idx=int(layer_idx))
        _DUMP_N['n'] += 1
    except Exception:
        pass


def compute_spread_norm(score_h, num_kv_heads, G, L, kernel_size, pooling, sg_probe_b=64):
    """per-kv-group top-B_probe union spread → budget-invariant [0,1]. 반환 (spread_norm, spread_raw).
       (A) 고정 probe(캐시 예산과 분리) + (C) 실제 달성범위 [B_probe, min(kvh·B_probe,L)] 정규화.
       Stage-1 _decide_share·Stage-2 _log_head_spread 공용(중복 제거)."""
    import numpy as np
    with torch.no_grad():
        sg_ks = max(1, kernel_size // 2)
        sg_ks = sg_ks if sg_ks % 2 == 1 else sg_ks + 1
        pool  = F.avg_pool1d if pooling == 'avgpool' else F.max_pool1d
        sp    = pool(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
        bsz       = sp.shape[0]
        scores_kv = sp.view(bsz, num_kv_heads, G, L).mean(dim=2)              # [bsz, kvh, L]
        B_probe   = max(1, min(int(sg_probe_b), L))
        topb      = scores_kv.topk(B_probe, dim=-1).indices
        U_min     = B_probe                                                   # 완전 합의
        U_max     = max(1, min(num_kv_heads * B_probe, L))                    # 완전 불일치
        denom     = max(U_max - U_min, 1e-6)
        sn_list, sr_list = [], []
        for b in range(bsz):
            union = set()
            for k in range(num_kv_heads):
                union.update(topb[b, k].tolist())
            u = len(union)
            sr_list.append(u / U_max)
            sn_list.append(min(1.0, max(0.0, (u - U_min) / denom)))
        return float(np.mean(sn_list)), float(np.mean(sr_list))


def _seedgrow_one(sc, B, tau, W, floor_mult):
    """1D 점수 sc 에서 seed+density-grow 로 정확히 B개 위치 선택. 반환 (정렬된 indices, 블록폭 list).
       grow: 이웃 ≥ max(τ·seed, floor). floor=top-(floor_mult·B)컷 → 흩어지면 width1, span 만 블록."""
    import numpy as np
    L = sc.shape[0]
    Bb = min(int(B), L)
    order = np.argsort(-sc)
    kf = min(int(round(floor_mult * Bb)), L - 1)
    floor = sc[order[kf]]
    sel = np.zeros(L, dtype=bool); cnt = 0; widths = []
    for seed in order:
        if cnt >= Bb:
            break
        if sel[seed]:
            continue
        thr = max(tau * sc[seed], floor)
        sel[seed] = True; cnt += 1; w = 1
        j = seed + 1
        while cnt < Bb and w < W and j < L and (not sel[j]) and sc[j] >= thr:
            sel[j] = True; cnt += 1; w += 1; j += 1
        j = seed - 1
        while cnt < Bb and w < W and j >= 0 and (not sel[j]) and sc[j] >= thr:
            sel[j] = True; cnt += 1; w += 1; j -= 1
        widths.append(w)
    return np.nonzero(sel)[0], widths


class KVTreeNode:
    def __init__(self, key_states, value_states, node_indices, node_id,
                 state_id=None,   # ← 추가: O(1) 역탐색용
                 parent=None):
        self.node_id     = node_id
        self.state_id    = state_id   # ← leaf 노드에만 저장
        self.key_states  = key_states
        self.value_states = value_states
        self.node_indices = node_indices
        self.children    = {}
        self.parent      = parent

    # parent is a weak back-reference: a strong one makes parent <-> children cycles, so every example's Stage-2 KV
    #   chunks stayed allocated until Python's cyclic GC ran. The root lives in the manager.
    @property
    def parent(self):
        return self._parent() if self._parent is not None else None

    @parent.setter
    def parent(self, node):
        self._parent = weakref.ref(node) if node is not None else None

    def add_child(self, state_id, child_node):
        self.children[state_id] = child_node
        child_node.parent = self

class AutonomousLookaheadTreeKVCache:
    def __init__(self, window_size=32, lookahead_size=8, max_capacity_prompt=128,
                 kernel_size=5, pooling='maxpool', max_radius=5, consensus_weight=0.3,
                 layer_idx=0, num_hidden_layers=16, beta=3, beta_final=1,
                 consensus_mode='fixed', consensus_w_lo=0.0, consensus_w_hi=0.5,
                 consensus_gamma=1.0, graph_method='pyramid', xlayer_alpha=0.0,
                 retrieval_chunk_size=8):
        self.window_size = window_size
        self.lookahead_size = lookahead_size
        self.max_capacity_prompt = max_capacity_prompt
        self.kernel_size = kernel_size
        self.target_past_capacity = self.max_capacity_prompt - self.window_size
        self.pooling = pooling

        self.leaf_pool = {}
        self.branch_counter = 0
        self.current_id = None
        self.max_radius = max_radius
        self.consensus_weight = consensus_weight

        # adaptive consensus weight (View A vs View B) 모드 파라미터
        #   fixed         : consensus_weight 고정 스칼라 (기존 동작)
        #   layer         : layer_idx 선형 스케줄 [w_lo, w_hi]
        #   global_entropy: cross-head vote 분포 집중도 → 배치별 스칼라
        #   head_entropy  : per-head attention 집중도 → 헤드별 벡터
        #   vote_gate     : 토큰별 vote gating (gamma 곡률)
        self.consensus_mode  = consensus_mode
        self.consensus_w_lo  = consensus_w_lo
        self.consensus_w_hi  = consensus_w_hi
        self.consensus_gamma = consensus_gamma
        # Stage-2 그래프 방식: 'snapkv'(v7) / 'pyramid'(v8) / 'retrieval'(chunk paging) / 'seedgrow'(가변 chunk)
        self.graph_method    = graph_method
        # retrieval: lookahead query 로 관련 '연속 chunk'를 통째로 가져옴 (scattered token 대신 block paging)
        self.retrieval_chunk_size = max(1, int(retrieval_chunk_size))
        # seedgrow(방법 A): seed(고점)에서 이웃 점수≥τ·seed 인 동안 좌우 확장(최대 W). 빽빽→큰 블록, 고립→토큰1.
        self.grow_tau        = 0.5   # 확장 임계 비율 (작을수록 큰 블록, 1=거의 토큰단위)
        self.grow_max_width  = 16    # 한 블록 최대 폭 (한 곳이 예산 독식 방지)
        # 절대 중요도 floor: 이웃이 top-(floor_mult·B) 급일 때만 확장 → "대부분 1, QA span 만 블록"
        self.grow_floor_mult = 1.0   # 작을수록 mostly-1(엄격), 클수록 gap-fill 허용(블록↑)
        # per-head 선택: True 면 헤드별 독립 seed-grow(SnapKV 처럼 distinct coverage↑, trec 류 보완)
        self.seedgrow_perhead = False
        # score diversity α: 1.0=합의만(denoising), <1.0=합의+위치다양성(trec 보완). shared 유지(GQA/tree 호환)
        self.sg_diversity_ratio = 1.0

        # cross-layer voting: 하위 레이어 누적 consensus 를 현재 레이어 선택 score 에 prior 로 가산
        #   xlayer_alpha=0 → 끔(현재 동작). cum_vote(입력)·last_vote(출력)는 루프가 깊이 순서로 전달.
        self.xlayer_alpha    = xlayer_alpha
        self.cum_vote        = None   # 하위 레이어 누적 vote [bsz, L] (루프가 주입)
        self.last_vote       = None   # 이 레이어 cross-head vote [bsz, L] (루프가 누적)

        # v8: pyramid budget params
        self.layer_idx        = layer_idx
        self.num_hidden_layers = num_hidden_layers
        self.beta             = max(beta, 1)              # candidate-pool(pyramid hub) 가파름
        self.beta_final       = max(beta_final, 1)        # final output budget 가파름 (1 → 모든 레이어 고정 = target_past_capacity)

        # 👑 [핵심] 트리의 절대적인 시작점 역할을 할 Dummy Root 생성
        # 텐서(K, V)와 인덱스는 모두 None으로 비워둡니다.
        self.tree_root = KVTreeNode(
            key_states=None, 
            value_states=None, 
            node_indices=None, 
            node_id="ROOT", 
            parent=None
        )

    def get_graph_v4_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
    ):
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        compute_dtype   = new_query_states.dtype

        # ── GQA 확장 ──────────────────────────────────────────────────
        num_kv_heads         = past_key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads
        past_key_states_exp  = (
            past_key_states.repeat_interleave(num_key_value_groups, dim=1)
            if num_key_value_groups > 1 else past_key_states
        )

        base_query = new_query_states[..., -all_window_size:, :]  # [bsz, h, actual_q, d]
        actual_q   = base_query.shape[-2]

        # ================================================================
        # [Step 0] 어텐션 스코어 → pooled  (fp32)
        # ================================================================
        raw_attn = torch.matmul(
            base_query.float(),
            past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)

        mask      = torch.full(
            (actual_q, actual_q),
            torch.finfo(torch.float32).min,
            device=raw_attn.device, dtype=torch.float32
        )
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]

        attn_prob = F.softmax(raw_attn, dim=-1)

        # [버그 2 수정] window_size=0 시 [:-0]이 [:0](빈 슬라이스)이 되는 문제 방지
        if self.window_size == 0:
            past_attn = attn_prob[:, :, -all_window_size:, :]
            non_win_k = past_key_states_exp
            non_win_v = past_value_states_exp
        else:
            past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
            non_win_k = past_key_states_exp[:, :, :-self.window_size, :]
            non_win_v = past_value_states_exp[:, :, :-self.window_size, :]
        score_map = past_attn.sum(dim=-2)                         # [bsz, h, L]  fp32

        if self.pooling == 'avgpool':
            pooled = F.avg_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
        else:
            pooled = F.max_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
        # pooled: fp32  [bsz, h, L]

        L         = non_win_k.shape[-2]
        max_budget = min(self.target_past_capacity, L)

        # ================================================================
        # [Step 1] 핵심 허브 선정
        # ================================================================
        hub_indices = pooled.topk(max_budget, dim=-1).indices     # [bsz, h, B]
        hub_indices = hub_indices.sort(dim=-1).values.long()

        idx_exp = hub_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        hub_k   = non_win_k.gather(2, idx_exp)                    # compute_dtype
        hub_v   = non_win_v.gather(2, idx_exp)                    # compute_dtype

        # ================================================================
        # [Step 5] 최근 window 결합
        # ================================================================
        if self.window_size == 0:
            return [("curr_graph_fusion",
                     hub_indices,
                     hub_k,
                     hub_v)]

        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len,
            device=hub_indices.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)

        final_indices  = torch.cat([hub_indices, recent_indices], dim=-1)

        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]

        final_branch_k = torch.cat([hub_k,  recent_k], dim=2)
        final_branch_v = torch.cat([hub_v,  recent_v], dim=2)

        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]

    

    def get_graph_v6_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None        # 1차 압축 인덱스 [bsz, h, B1] : [1, 32, 480]
    ):
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        compute_dtype   = new_query_states.dtype

        # ── GQA 확장 ──────────────────────────────────────────────────
        num_kv_heads         = past_key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads
        past_key_states_exp  = (
            past_key_states.repeat_interleave(num_key_value_groups, dim=1)
            if num_key_value_groups > 1 else past_key_states
        )

        base_query = new_query_states[..., -all_window_size:, :]       # [bsz, h, actual_q, d]
        actual_q   = base_query.shape[-2]

        non_win_k = past_key_states_exp[:, :, :-self.window_size, :]   # compute_dtype
        non_win_v = past_value_states_exp[:, :, :-self.window_size, :]
        L         = non_win_k.shape[-2]
        max_budget = min(self.target_past_capacity, L)

        # ================================================================
        # [Step 0] Q×K 어텐션 스코어 → pooled
        # ================================================================
        raw_attn = torch.matmul(
            base_query.float(),
            past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)                                        # fp32

        mask      = torch.full(
            (actual_q, actual_q),
            torch.finfo(torch.float32).min,
            device=raw_attn.device, dtype=torch.float32
        )
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]

        attn_prob = F.softmax(raw_attn, dim=-1)                        # fp32
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_map = past_attn.sum(dim=-2)                              # [bsz, h, L]

        if self.pooling == 'avgpool':
            pooled = F.avg_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
        else:
            pooled = F.max_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
                                                                    # fp32 [bsz, h, L]

        # ================================================================
        # [Step 1] View B: Q×K score 기반 허브 선정
        # ================================================================
        hub_indices = pooled.topk(max_budget, dim=-1).indices          # [bsz, h, B]
        hub_indices = hub_indices.sort(dim=-1).values.long()

        # ================================================================
        # [Step 2] 멀티뷰(A+B) 후보풀 합집합
        # ================================================================
        union_mask = torch.zeros(bsz, num_q_heads, L,
                                 device=non_win_k.device, dtype=torch.bool)
        union_mask.scatter_(-1, hub_indices, True)                     # View B
        if indices_kv is not None:
            stage1_indices = indices_kv.long()
            union_mask.scatter_(-1, stage1_indices, True)              # View A

        # 헤드별 실제 union 멤버 수 (패딩 추적용)
        valid_counts = union_mask.long().sum(dim=-1)                   # [bsz, h]
        union_size   = int(valid_counts.max().item())

        # 벡터화: descending stable sort → True 위치가 앞으로 모임
        _, sorted_pos = union_mask.long().sort(dim=-1, descending=True, stable=True)
        cand_indices  = sorted_pos[:, :, :union_size]                  # [bsz, h, union_size]
        # stable sort가 동일 값 내 순서를 보존하므로 이미 위치 오름차순
        # 패딩 마스크: 실제 멤버 범위를 벗어난 슬롯
        slot_range   = torch.arange(union_size, device=union_mask.device).view(1, 1, -1)
        pad_mask     = slot_range >= valid_counts.unsqueeze(-1)        # [bsz, h, union_size]

        # ================================================================
        # [Step 3] 후보풀 K, V 수집
        # ================================================================
        c_idx_exp = cand_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        cand_k    = non_win_k.gather(2, c_idx_exp)                     # compute_dtype
        cand_v    = non_win_v.gather(2, c_idx_exp)                     # compute_dtype

        # ================================================================
        # [Step 4] 뷰별 스코어 계산
        # ================================================================
        def _normalize(x):
            x_min = x.min(dim=-1, keepdim=True).values
            x_max = x.max(dim=-1, keepdim=True).values
            return (x - x_min) / ((x_max - x_min).clamp(min=1e-9))

        # View A: Stage1 LAQ 선택 여부 (binary 보너스)
        #   lookahead query 기반 Stage1 선택 토큰에 균등 보너스 부여.
        if indices_kv is not None:
            view_a_full  = torch.zeros(bsz, num_q_heads, L,
                                       device=non_win_k.device, dtype=torch.float32)
            view_a_full.scatter_(-1, stage1_indices, 1.0)
            view_a_score = view_a_full.gather(-1, cand_indices)        # [bsz, h, C] ∈{0,1}
        else:
            view_a_score = torch.ones(bsz, num_q_heads, union_size,
                                      device=non_win_k.device, dtype=torch.float32)

        # View B: Q×K 어텐션 스코어 (현재 prefill query 기준)
        view_b_score = pooled.gather(-1, cand_indices)                 # fp32 [bsz, h, C]

        # 패딩 슬롯 스코어를 0으로 마스킹
        view_a_score = view_a_score.masked_fill(pad_mask, 0.0)
        view_b_score = view_b_score.masked_fill(pad_mask, 0.0)

        # ── 앙상블: w_a=0.3 (LAQ binary 보너스) + w_b=0.7 (Q×K 중요도) ─
        ensemble_score = (
            0.2 * _normalize(view_a_score)
          + 0.8 * _normalize(view_b_score)
        )                                                              # [bsz, h, C]
        ensemble_score = ensemble_score.masked_fill(pad_mask, 0.0)

        # ================================================================
        # [Step 6] 앙상블 score 기반 최종 max_budget 선택
        # ================================================================
        final_local_idx  = ensemble_score.topk(max_budget, dim=-1).indices
        final_local_idx  = final_local_idx.sort(dim=-1).values.long() # [bsz, h, max_budget]

        final_global_idx = cand_indices.gather(-1, final_local_idx)   # [bsz, h, max_budget]

        f_idx_exp    = final_local_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k  = cand_k.gather(2, f_idx_exp)                    # compute_dtype
        final_hub_v  = cand_v.gather(2, f_idx_exp)                    # compute_dtype

        # ================================================================
        # [Step 7] 최근 window 결합
        # ================================================================
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len,
            device=hub_indices.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)

        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)

        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]

        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)

        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]


    # ================================================================
    # v8 helper: PyramidKV budget for Stage-2 View B candidate selection
    # ================================================================
    def _get_pyramid_budget(self, beta=None):
        """
        PyramidKV formula applied to Stage-2 budget selection.

        beta 인자로 두 가지 용도에 재사용한다:
          - beta(=self.beta)        → hub_indices(후보풀/consensus) 크기
          - beta_final(=self.beta_final) → 최종 출력 budget 크기

        반환값:
          - 얕은 레이어: 큰 반환값 → 넓게 보존 → 다양성 ↑
          - 깊은 레이어: 작은 반환값 → 핵심만 엄선 → 집중도 ↑
          - beta == 1 → 모든 레이어에서 상수 B(=target_past_capacity) 반환 (고정 budget)

        Formula (PyramidKVCluster 동일):
          min_num = B // beta
          max_num = 2*B - min_num       # B 초과 가능 (얕은 레이어)
          steps   = (max_num - min_num) // (N - 1)
          budget  = max_num - layer_idx * steps
        """
        B       = self.target_past_capacity        # max_capacity_prompt - window_size
        N       = self.num_hidden_layers
        beta    = self.beta if beta is None else max(beta, 1)
        min_num = max(1, int(B // beta))
        max_num = max(min_num, int(2 * B - B // beta))   # may exceed B (intended)
        if N <= 1:
            return int(max_num)
        steps   = (max_num - min_num) / (N - 1)    # float steps: 레이어 평균 = B (총합 = B·N)
        budget  = round(max_num - self.layer_idx * steps)
        return int(max(min_num, budget))           # lower-bounded at min_num (float beta 대비 int)

    def _pyramid_budget_total(self, beta=None):
        """전 레이어 _get_pyramid_budget 합 (= 클램프 없는 이론 총합). 보존 검증/로깅용."""
        B       = self.target_past_capacity
        N       = self.num_hidden_layers
        beta    = self.beta if beta is None else max(beta, 1)
        min_num = max(1, int(B // beta))
        max_num = max(min_num, int(2 * B - B // beta))
        if N <= 1:
            return int(max_num)
        steps = (max_num - min_num) / (N - 1)
        return int(sum(max(min_num, round(max_num - l * steps)) for l in range(N)))

    # ================================================================
    # adaptive consensus weight 앙상블 (v7/v8 공용)
    #   View A(cross-head consensus) vs View B(per-head Q×K) 의 가중 합을
    #   self.consensus_mode 에 따라 순차 실험 가능하도록 if/elif 로 분기.
    #   모든 입력은 ensemble 시점에 이미 계산되어 있는 텐서만 사용 (추가 학습 X).
    #
    #   인자:
    #     view_a_score : [bsz, h, US] 후보별 vote 수 ∈[0, H] (pad_mask 적용됨)
    #     view_b_score : [bsz, h, US] 후보별 pooled Q×K   (pad_mask 적용됨)
    #     pad_mask     : [bsz, h, US] True=패딩 슬롯
    #     vote_count   : [bsz, L]     cross-head vote 분포 (global_entropy 용)
    #     pooled       : [bsz, h, L]  per-head Q×K 분포    (head_entropy 용)
    #     num_q_heads  : H,  L : non-window 길이
    #   반환: ensemble_score [bsz, h, US] (pad_mask 적용)
    # ================================================================
    def _ensemble_score(self, view_a_score, view_b_score, pad_mask,
                        vote_count, pooled, num_q_heads, L):
        def _normalize(x):
            x_min = x.min(dim=-1, keepdim=True).values
            x_max = x.max(dim=-1, keepdim=True).values
            return (x - x_min) / ((x_max - x_min).clamp(min=1e-9))

        norm_a = _normalize(view_a_score)
        norm_b = _normalize(view_b_score)

        mode = getattr(self, 'consensus_mode', 'fixed')
        w_lo = getattr(self, 'consensus_w_lo', 0.0)
        w_hi = getattr(self, 'consensus_w_hi', 0.5)
        log_L = math.log(max(L, 2))

        if mode == 'fixed':
            # 제안 0: 고정 스칼라 (기존 동작)
            w_a = getattr(self, 'consensus_weight', 0.3)
            ensemble = w_a * norm_a + (1.0 - w_a) * norm_b

        elif mode == 'layer':
            # 제안 1: layer_idx 선형 스케줄 (입력 무관)
            denom = max(self.num_hidden_layers - 1, 1)
            w_a   = w_lo + (w_hi - w_lo) * (self.layer_idx / denom)
            ensemble = w_a * norm_a + (1.0 - w_a) * norm_b

        elif mode == 'global_entropy':
            # 제안 2: cross-head vote 분포 집중도 → 배치별 스칼라
            #   집중↑(엔트로피↓) → 합의 강함 → w_a↑
            p   = vote_count / vote_count.sum(-1, keepdim=True).clamp(min=1e-9)  # [bsz, L]
            ent = -(p * (p + 1e-9).log()).sum(-1) / log_L                       # [bsz] ∈[0,1]
            w_a = (w_lo + (w_hi - w_lo) * (1.0 - ent)).view(-1, 1, 1)
            ensemble = w_a * norm_a + (1.0 - w_a) * norm_b

        elif mode == 'head_entropy':
            # 제안 3: per-head attention 집중도 → 헤드별 벡터
            #   날카로운 헤드(엔트로피↓) → 자기 Q×K 신뢰 → w_a↓
            ph    = pooled / pooled.sum(-1, keepdim=True).clamp(min=1e-9)        # [bsz, h, L]
            ent_h = -(ph * (ph + 1e-9).log()).sum(-1) / log_L                   # [bsz, h] ∈[0,1]
            w_a   = (w_lo + (w_hi - w_lo) * ent_h).unsqueeze(-1)                # [bsz, h, 1]
            ensemble = w_a * norm_a + (1.0 - w_a) * norm_b

        elif mode == 'vote_gate':
            # 제안 4: 토큰별 vote gating (합의 강한 토큰에서만 View A 신뢰)
            gamma = getattr(self, 'consensus_gamma', 1.0)
            g = (view_a_score / max(num_q_heads, 1)).clamp(0.0, 1.0) ** gamma    # [bsz, h, US]
            ensemble = g * norm_a + (1.0 - g) * norm_b

        else:
            raise ValueError(f"unknown consensus_mode: {mode}")

        return ensemble.masked_fill(pad_mask, 0.0)                              # [bsz, h, US]

    # ================================================================
    # get_graph_v8_indices: v7 + PyramidKV layer-adaptive budget
    # ================================================================
    def get_graph_v8_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None        # Stage-1 압축 인덱스 [bsz, h, B1]
    ):
        """
        v7의 cross-head consensus voting + PyramidKV 레이어별 budget(pyramidkv 형태).

        구조:
          - hub_budget = _get_pyramid_budget(beta)        → voting hub 크기 (각 헤드 vote 후보)
          - final_budget = _get_pyramid_budget(beta_final) → 최종 출력 크기 (레이어별 가변)
          - voting: 각 헤드 top-hub_budget → vote_count(cross-head consensus)
          - ensemble: View A(consensus) + View B(Q×K) → consensus_mode 가중
          - Stage-1 인덱스(indices_kv, '1번째')는 boost 로 항상 우선 보존하고,
            Stage-1 과 겹치지 않는 voting 상위 토큰을 final_budget 까지 concat.
            (= 최종 = Stage-1 ∪ (Stage-1 비중복 voting 상위), 크기 = final_budget)

        효과:
          - 얕은 레이어: budget 크다 → 더 많은 토큰 보존
          - 깊은 레이어: budget 작다 → 핵심 토큰만
          - Stage-1 의 LAQ 선택을 보존하면서 consensus 로 보완.
        """
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size

        # ── GQA 확장 ──────────────────────────────────────────────────
        num_kv_heads         = past_key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads
        past_key_states_exp  = (
            past_key_states.repeat_interleave(num_key_value_groups, dim=1)
            if num_key_value_groups > 1 else past_key_states
        )

        base_query = new_query_states[..., -all_window_size:, :]       # [bsz, h, actual_q, d]
        actual_q   = base_query.shape[-2]

        non_win_k  = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v  = past_value_states_exp[:, :, :-self.window_size, :]
        L          = non_win_k.shape[-2]

        # 레이어별 PyramidKV budget (pyramidkv 형태)
        #   hub_budget(beta)        → voting hub 크기 (각 헤드가 vote 할 후보 수)
        #   final_budget(beta_final)→ 최종 출력 컨텍스트 토큰 수
        hub_budget   = min(self._get_pyramid_budget(self.beta),       L)
        final_budget = min(self._get_pyramid_budget(self.beta_final), L)

        # 레이어 0 에서 전체 예산 보존 확인 로그 (클램프 없는 이론 총합 vs SnapKV 총합)
        if self.layer_idx == 0:
            B      = self.target_past_capacity                         # max_cap - window
            N      = self.num_hidden_layers
            ctx_tot = self._pyramid_budget_total(self.beta_final)       # Σ final_budget (context)
            print(f"[v8 budget-total] Σfinal_budget={ctx_tot} ideal(N*B)={N*B} "
                  f"| +window: Σcache={ctx_tot + N*self.window_size} "
                  f"snapkv(N*max_cap)={N*(B + self.window_size)} "
                  f"| match={ctx_tot == N*B} (B={B} N={N} win={self.window_size} "
                  f"beta_final={self.beta_final})  [L={L}: 짧으면 min(budget,L) 클램프로 감소 가능]")

        # ================================================================
        # [Step 0] Q×K 어텐션 스코어 → pooled  [bsz, h, L]
        # ================================================================
        raw_attn = torch.matmul(
            base_query.float(),
            past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)

        mask      = torch.full(
            (actual_q, actual_q),
            torch.finfo(torch.float32).min,
            device=raw_attn.device, dtype=torch.float32
        )
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]

        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_map = past_attn.sum(dim=-2)                              # [bsz, h, L]

        if self.pooling == 'avgpool':
            pooled = F.avg_pool1d(score_map, kernel_size=self.kernel_size,
                                  padding=self.kernel_size // 2, stride=1)
        else:
            pooled = F.max_pool1d(score_map, kernel_size=self.kernel_size,
                                  padding=self.kernel_size // 2, stride=1)
                                                                       # fp32 [bsz, h, L]

        # ================================================================
        # [Step 1] Voting — 각 헤드 top-budget → cross-head consensus (v7 동일)
        # ================================================================
        hub_indices = pooled.topk(hub_budget, dim=-1).indices          # [bsz, h, hub_budget] (beta)
        vote_full   = torch.zeros(bsz, num_q_heads, L,
                                  device=pooled.device, dtype=torch.float32)
        vote_full.scatter_(-1, hub_indices, 1.0)                       # [bsz, h, L] 0/1
        vote_count   = vote_full.sum(dim=1)                            # [bsz, L] ∈[0, H]
        vote_count_h = vote_count.unsqueeze(1).expand(-1, num_q_heads, -1)  # [bsz, h, L]

        # cross-layer 누적용: 이 레이어의 (unbiased) cross-head consensus 저장 → 루프가 상위 레이어로 누적
        self.last_vote = vote_count.detach()                          # [bsz, L]

        # ================================================================
        # [Step 2] 앙상블 스코어 (consensus_mode) — 전체 L 에 대해 계산
        #   View A: cross-head consensus(vote_count) / View B: per-head Q×K(pooled)
        # ================================================================
        no_pad   = torch.zeros(bsz, num_q_heads, L, device=pooled.device, dtype=torch.bool)
        ensemble = self._ensemble_score(
            vote_count_h, pooled, no_pad, vote_count, pooled, num_q_heads, L,
        )                                                              # [bsz, h, L]

        # ================================================================
        # [Step 3] Stage-1(1번째, indices_kv) 우선 보존 + 비중복 voting concat
        #   - Stage-1 토큰에 큰 boost → topk(budget) 가 Stage-1 을 항상 먼저 선택
        #   - 남는 자리는 consensus 상위(Stage-1 과 안 겹치는) 토큰으로 채움
        #   - 결과: Stage-1 ∪ (Stage-1 과 겹치지 않는 voting 상위) 를 budget 까지 concat
        # ================================================================
        score = ensemble
        # Stage-1(1번째, indices_kv) 우선 보존 (tier1): 큰 boost → topk 가 Stage-1 먼저 선택
        if indices_kv is not None:
            s1_mask = torch.zeros(bsz, num_q_heads, L, device=pooled.device, dtype=torch.bool)
            s1_mask.scatter_(-1, indices_kv.long(), True)              # 1번째(Stage-1) 마스크
            score = score + 1.0e4 * s1_mask.float()                    # Stage-1 우선 boost
        # cross-layer complement (tier2): 강한 prior(하위 누적 vote 상위) 토큰이 ensemble 으로 안 뽑혀도
        #   budget 내에 강제 추가. n_reserve = round(alpha * final_budget) 슬롯 (1e4 Stage-1 > 1e2 prior > ensemble).
        cum_vote  = getattr(self, 'cum_vote', None)
        alpha     = getattr(self, 'xlayer_alpha', 0.0)
        n_reserve = 0
        if cum_vote is not None and alpha > 0.0 and final_budget > 0:
            n_reserve = max(0, min(int(round(alpha * final_budget)), final_budget))
            if n_reserve > 0:
                topcv_idx  = cum_vote.topk(n_reserve, dim=-1).indices  # [bsz, n_reserve] 강한 prior
                prior_mask = torch.zeros(bsz, L, device=pooled.device, dtype=score.dtype)
                prior_mask.scatter_(-1, topcv_idx, 1.0)
                score = score + 1.0e2 * prior_mask.unsqueeze(1)        # tier2 boost → budget 내 강제 추가

        final_global_idx = score.topk(final_budget, dim=-1).indices   # 출력 크기 = final_budget (beta_final)
        final_global_idx = final_global_idx.sort(dim=-1).values.long() # [bsz, h, budget]

        # ── 레이어 정보 / 갯수 로깅 ──────────────────────────────────────
        s1_cnt = int(indices_kv.shape[-1]) if indices_kv is not None else 0
        kept   = int(final_global_idx.shape[-1])                       # 선택된 context 토큰 수 (per head)
        if indices_kv is not None:
            # Stage-1 중 최종 선택에 포함된 수(헤드0 기준) → Stage-1 보존율 확인
            s1_set    = set(indices_kv[0, 0].tolist())
            fin_set   = set(final_global_idx[0, 0].tolist())
            s1_kept   = len(s1_set & fin_set)
            new_cnt   = kept - s1_kept                                 # 비중복 voting concat 수
        else:
            s1_kept, new_cnt = 0, kept
        print(f"[v8 layer {self.layer_idx}] hub_budget={hub_budget} final_budget={final_budget} "
              f"L={L} | kept={kept}(+win{self.window_size}) | stage1={s1_cnt} kept={s1_kept} new={new_cnt} "
              f"| beta={self.beta} beta_final={self.beta_final} xlayer_a={getattr(self,'xlayer_alpha',0.0)} "
              f"reserve={n_reserve}")

        # ================================================================
        # [Step 4] K, V 수집
        # ================================================================
        f_idx_exp   = final_global_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = non_win_k.gather(2, f_idx_exp)
        final_hub_v = non_win_v.gather(2, f_idx_exp)

        # ================================================================
        # [Step 5] 최근 window 결합
        # ================================================================
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len,
            device=pooled.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)

        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]

        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)

        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]

    def get_graph_v7_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None        # 1차 압축 인덱스 [bsz, h, B1]
    ):
        """
        View A: Cross-head consensus — 헤드 전체에서 동시에 선택된 토큰에 보너스.
        View B: per-head Q×K 어텐션 스코어.
        단일 헤드가 주목하는 토큰(head-specific retrieval)보다
        여러 헤드가 공통으로 주목하는 토큰(universal importance)을 우대.
        """
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        compute_dtype   = new_query_states.dtype

        # ── GQA 확장 ──────────────────────────────────────────────────
        num_kv_heads         = past_key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads
        past_key_states_exp  = (
            past_key_states.repeat_interleave(num_key_value_groups, dim=1)
            if num_key_value_groups > 1 else past_key_states
        )

        base_query = new_query_states[..., -all_window_size:, :]       # [bsz, h, actual_q, d]
        actual_q   = base_query.shape[-2]

        non_win_k = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v = past_value_states_exp[:, :, :-self.window_size, :]
        L         = non_win_k.shape[-2]
        max_budget = min(self.target_past_capacity, L)
        # ================================================================
        # [Step 0] Q×K 어텐션 스코어 → pooled
        # ================================================================
        raw_attn = torch.matmul(
            base_query.float(),
            past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)

        mask      = torch.full(
            (actual_q, actual_q),
            torch.finfo(torch.float32).min,
            device=raw_attn.device, dtype=torch.float32
        )
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]

        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_map = past_attn.sum(dim=-2)                              # [bsz, h, L]

        if self.pooling == 'avgpool':
            pooled = F.avg_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
        else:
            pooled = F.max_pool1d(score_map, kernel_size=self.kernel_size,
                                padding=self.kernel_size // 2, stride=1)
                                                                    # fp32 [bsz, h, L]

        # ================================================================
        # [Step 1] View B — per-head Q×K topk
        # ================================================================
        hub_indices = pooled.topk(max_budget, dim=-1).indices          # [bsz, h, B]
        hub_indices = hub_indices.sort(dim=-1).values.long()

        # ================================================================
        # [Step 1.5] View A — Cross-head consensus
        #   각 위치를 Top-B에 포함시킨 헤드의 수를 집계.
        #   vote_count[b, pos] ∈ [0, num_q_heads]
        #   모든 헤드가 동의한 토큰 → 범용 중요 토큰.
        # ================================================================
        vote_full  = torch.zeros(bsz, num_q_heads, L,
                                 device=pooled.device, dtype=torch.float32)
        vote_full.scatter_(-1, hub_indices, 1.0)                       # [bsz, h, L] 0/1
        vote_count = vote_full.sum(dim=1)                              # [bsz, L] ∈[0, h]
        # 헤드 차원 확장: 모든 헤드가 동일한 consensus 점수를 공유
        vote_count_h = vote_count.unsqueeze(1).expand(-1, num_q_heads, -1)  # [bsz, h, L]

        # ================================================================
        # [Step 2] 후보풀 합집합 (Stage1 + View B)
        # ================================================================
        union_mask = torch.zeros(bsz, num_q_heads, L,
                                 device=non_win_k.device, dtype=torch.bool)
        union_mask.scatter_(-1, hub_indices, True)                     # View B
        if indices_kv is not None:
            stage1_indices = indices_kv.long()
            union_mask.scatter_(-1, stage1_indices, True)              # Stage1 (LAQ)

        valid_counts = union_mask.long().sum(dim=-1)                   # [bsz, h]
        union_size   = int(valid_counts.max().item())

        _, sorted_pos = union_mask.long().sort(dim=-1, descending=True, stable=True)
        cand_indices  = sorted_pos[:, :, :union_size]                  # [bsz, h, union_size]
        slot_range    = torch.arange(union_size, device=union_mask.device).view(1, 1, -1)
        pad_mask      = slot_range >= valid_counts.unsqueeze(-1)       # [bsz, h, union_size]

        # ================================================================
        # [Step 3] 후보풀 K, V 수집
        # ================================================================
        c_idx_exp = cand_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        cand_k    = non_win_k.gather(2, c_idx_exp)
        cand_v    = non_win_v.gather(2, c_idx_exp)

        # ================================================================
        # [Step 4] 앙상블 스코어 (consensus_mode 에 따라 adaptive w_a)
        # ================================================================
        # View A: cross-head consensus (0~num_q_heads, 헤드 공통)
        view_a_score = vote_count_h.gather(-1, cand_indices).masked_fill(pad_mask, 0.0)

        # View B: per-head Q×K pooled score
        view_b_score = pooled.gather(-1, cand_indices).masked_fill(pad_mask, 0.0)

        ensemble_score = self._ensemble_score(
            view_a_score, view_b_score, pad_mask,
            vote_count, pooled, num_q_heads, L,
        )                                                              # [bsz, h, union_size]

        # ================================================================
        # [Step 5] topk 최종 선택
        # ================================================================
        final_local_idx  = ensemble_score.topk(max_budget, dim=-1).indices
        final_local_idx  = final_local_idx.sort(dim=-1).values.long() # [bsz, h, max_budget]
        final_global_idx = cand_indices.gather(-1, final_local_idx)   # [bsz, h, max_budget]

        f_idx_exp   = final_local_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = cand_k.gather(2, f_idx_exp)
        final_hub_v = cand_v.gather(2, f_idx_exp)

        # ================================================================
        # [Step 6] 최근 window 결합
        # ================================================================
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len,
            device=hub_indices.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)

        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]

        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)

        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]

    # ================================================================
    # get_graph_retrieval_indices: 방향1 — chunk 단위 retrieval (block paging)
    # ================================================================
    def get_graph_retrieval_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None        # Stage-1 인덱스 (선택적 boost; 기본 미사용 — 순수 retrieval 비교용)
    ):
        """방향1: scattered token selection 대신 '연속 chunk(블록)'를 통째로 retrieval.
           - lookahead+window query 로 토큰 relevance 계산 → chunk(크기 C) 단위 합산 → top chunk 선택.
           - 선택된 chunk 토큰을 원위치 그대로 보존(local coherence) + 최근 window 결합.
           - 예산: keep_chunks = (target_past_capacity // C) → 보존 토큰 ≈ B (SnapKV 와 동일 예산).
           needle 이 들어있는 '문맥 블록'을 통째로 가져오는 retrieval 방식."""
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        C               = self.retrieval_chunk_size

        # GQA 확장
        num_kv_heads = past_key_states.shape[1]
        ng = num_q_heads // num_kv_heads
        past_key_states_exp = past_key_states.repeat_interleave(ng, dim=1) if ng > 1 else past_key_states

        base_query = new_query_states[..., -all_window_size:, :]
        actual_q   = base_query.shape[-2]
        non_win_k  = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v  = past_value_states_exp[:, :, :-self.window_size, :]
        L          = non_win_k.shape[-2]

        # ── 토큰 relevance: lookahead+window query attention (v8 과 동일 스코어) ──
        raw_attn = torch.matmul(
            base_query.float(), past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)
        mask      = torch.full((actual_q, actual_q), torch.finfo(torch.float32).min,
                               device=raw_attn.device, dtype=torch.float32)
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]
        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]   # [bsz,h,aw,L]
        tok_score = past_attn.sum(dim=-2).sum(dim=1)                          # [bsz, L] cross-head·query

        # ── chunk 단위 집계 → top chunk 선택 (예산 = B 토큰) ──
        n_chunks = (L + C - 1) // C
        pad = n_chunks * C - L
        ts = F.pad(tok_score, (0, pad), value=float('-inf')) if pad > 0 else tok_score
        chunk_score = ts.view(bsz, n_chunks, C)
        chunk_score = torch.where(torch.isinf(chunk_score), torch.zeros_like(chunk_score), chunk_score).sum(dim=-1)  # [bsz,n_chunks]

        B = min(self.target_past_capacity, L)
        keep_chunks = max(1, min(n_chunks, B // C if B >= C else 1))         # 보존 토큰 ≈ B (≤ 예산)
        top_c = chunk_score.topk(keep_chunks, dim=-1).indices                # [bsz, keep_chunks]
        top_c = top_c.sort(dim=-1).values

        # chunk → 연속 토큰 인덱스 (원위치 보존), L-1 로 클램프(마지막 chunk 패딩 안전)
        offs = torch.arange(C, device=tok_score.device)
        idx  = (top_c.unsqueeze(-1) * C + offs).reshape(bsz, -1).clamp_(max=L - 1)  # [bsz, keep_chunks*C]
        idx  = idx.sort(dim=-1).values
        final_global_idx = idx.unsqueeze(1).expand(bsz, num_q_heads, -1).contiguous()  # 모든 head 공유(page)

        # 로깅
        print(f"[retrieval layer {self.layer_idx}] C={C} L={L} n_chunks={n_chunks} "
              f"keep_chunks={keep_chunks} kept={final_global_idx.shape[-1]}(+win{self.window_size}) B={B}")

        # K,V 수집 + 최근 window 결합 (v8 과 동일 포맷)
        f_idx_exp   = final_global_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = non_win_k.gather(2, f_idx_exp)
        final_hub_v = non_win_v.gather(2, f_idx_exp)
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len, device=tok_score.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)
        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]
        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)
        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]

    # ================================================================
    # adaptive W 추정: Stage-1 indices_kv 흩어짐 → chunk width 자동 결정
    # ================================================================
    def _estimate_adaptive_W(self, indices_kv, L, ng, num_kv_heads, W_max):
        """Stage-1 indices_kv의 spread(흩어짐)로 adaptive chunk width W를 추정.

        spread_ratio = |kv-group 선택 위치 union| / min(kvh·B1, L)

          - High spread (trec: demo 위치 분산) → ratio ≈ 1 → W = 1
            (블록 확장 없이 개별 토큰 단위 선택 → 고밀도 context 대응)
          - Low spread  (QA: 정답 span 집중)   → ratio ≈ 0 → W = W_max
            (연속 블록 구조 적극 활용 → 지역성이 강한 context 대응)

        adaptive_W = max(1, round(W_max × (1 − spread_ratio)))
        """
        import numpy as np
        _, qh, B1 = indices_kv.shape
        idx_np = indices_kv[0].detach().cpu().numpy()   # [qh, B1]

        # kv-group 대표 q-head(grp * ng)의 union으로 spread 계산
        union = set()
        for k in range(num_kv_heads):
            union.update(idx_np[k * ng].tolist())

        max_possible = max(1, min(num_kv_heads * B1, L))
        spread_ratio = len(union) / max_possible

        # 최소 가능 spread = 1/kvh (모든 그룹이 동일 위치 선택 시)
        # 범위 [min_spread, 1] → [0, 1] 로 정규화 → W_max(집중) ~ 1(분산)
        min_spread   = 1.0 / max(num_kv_heads, 1)
        spread_norm  = max(0.0, (spread_ratio - min_spread) / max(1.0 - min_spread, 1e-6))
        adaptive_W   = max(1, round(W_max * (1.0 - spread_norm)))

        if getattr(self, 'layer_idx', 0) == 0:
            print(f"[adaptive-W] spread={spread_ratio:.3f} "
                  f"union={len(union)}/{max_possible} W_max={W_max} → W={adaptive_W}")
        return adaptive_W

    # ================================================================
    # get_graph_seedgrow_indices: 방법 A — budget 내 가변 chunk (seed + density-grow)
    # ================================================================
    def get_graph_seedgrow_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None
    ):
        """한 budget(B) 안에서 chunk 크기를 가변으로: 점수 높은 seed 에서 이웃 점수가 τ·seed 이상인 동안
           좌우로 확장(최대 W) → 빽빽한 곳은 큰 블록, 고립된 peak 는 토큰 1개. 총 토큰 = B 정확히.
           ChunkKV(고정 블록)·SnapKV(순수 토큰) 사이의 연속적 중간 지대."""
        import numpy as np
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        tau   = float(self.grow_tau)
        W     = max(1, int(self.grow_max_width))
        if getattr(self, 'layer_idx', 0) == 0:
            print(f"[seedgrow] CALLED layer0 share_ratio={getattr(self,'sg_share_ratio',1.0)} "
                  f"W={W} tau={tau} floor={getattr(self,'grow_floor_mult',1.0)}")

        num_kv_heads = past_key_states.shape[1]
        ng = num_q_heads // num_kv_heads
        past_key_states_exp = past_key_states.repeat_interleave(ng, dim=1) if ng > 1 else past_key_states

        base_query = new_query_states[..., -all_window_size:, :]
        actual_q   = base_query.shape[-2]
        non_win_k  = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v  = past_value_states_exp[:, :, :-self.window_size, :]
        L          = non_win_k.shape[-2]

        # 토큰 relevance (retrieval 과 동일 스코어)
        raw_attn = torch.matmul(
            base_query.float(), past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)
        mask      = torch.full((actual_q, actual_q), torch.finfo(torch.float32).min,
                               device=raw_attn.device, dtype=torch.float32)
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]
        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_h   = past_attn.sum(dim=-2)                                    # [bsz, h, L] per-head 점수

        B          = min(self._get_pyramid_budget(self.beta_final), L)   # pyramid per-layer 예산(mean-preserving, beta_final=1→균일)
        floor_mult = float(getattr(self, 'grow_floor_mult', 1.0))

        # adaptive W: score 집중도로 chunk width 자동 결정
        # top-B 토큰이 전체 mass 중 차지하는 비율 → 높으면(QA: span 집중) W 크게, 낮으면(trec: 분산) W=1
        with torch.no_grad():
            sc_f         = score_h.float()                                    # [bsz, qh, L]
            topk_mass    = sc_f.topk(B, dim=-1).values.sum(dim=-1)           # [bsz, qh]
            total_mass   = sc_f.sum(dim=-1).clamp(min=1e-9)                  # [bsz, qh]
            concentration = (topk_mass / total_mass).mean().item()           # scalar
        W = max(1, round(W * concentration))
        if getattr(self, 'layer_idx', 0) == 0:
            print(f"[adaptive-W] concentration={concentration:.3f} → W={W}")

        if tau >= 1.0:
            # tau=1: pooling → per-head top-k (update_kv_LAQ 동일)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(score_h, kernel_size=self.kernel_size,
                                          padding=self.kernel_size // 2, stride=1)
            else:
                attn_cache = F.max_pool1d(score_h, kernel_size=self.kernel_size,
                                          padding=self.kernel_size // 2, stride=1)
            final_global_idx = attn_cache[..., :L].topk(B, dim=-1).indices        # [bsz, qh, B] per-head
        else:
            # tau<1: pooling 없이 raw score → per-head seedgrow
            scn        = score_h.detach().float().cpu().numpy()                    # [bsz, qh, L]
            widths_log = []
            idx_list   = []
            for b in range(bsz):
                head_list = []
                for h in range(num_q_heads):
                    idx_h, ww = _seedgrow_one(scn[b, h], B, tau, W, floor_mult)
                    widths_log += ww
                    head_list.append(torch.as_tensor(idx_h, device=score_h.device, dtype=torch.long))
                idx_list.append(torch.stack(head_list, dim=0))                     # [qh, B]
            final_global_idx = torch.stack(idx_list, dim=0)                        # [bsz, qh, B] per-head
            if widths_log:
                wl = np.array(widths_log)
                _sg_accumulate(getattr(self, 'cur_dataset', '?'),
                               float(wl.mean()), float((wl == 1).mean()),
                               len(wl), int(wl.max()),
                               do_log=(self.layer_idx == 0))

        # K,V 수집 + 최근 window 결합
        f_idx_exp   = final_global_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = non_win_k.gather(2, f_idx_exp)
        final_hub_v = non_win_v.gather(2, f_idx_exp)
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len, device=score_h.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)
        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]
        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)
        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]


    def _log_head_spread(self, score_h, B, num_kv_heads, G, L):
        """spread_norm(공유 헬퍼 compute_spread_norm) 계산 + per-dataset wandb 로그 (v2/v3 공용).
           높음 → head 불일치(trec류)→per-head, 낮음 → 합의(QA류)→shared."""
        spread_norm, spread_raw = compute_spread_norm(
            score_h, num_kv_heads, G, L, self.kernel_size, self.pooling,
            getattr(self, 'sg_probe_b', 64))
        # 표본 정합 로깅(option 1): seq_len 하한 이상 샘플만 bf_spread 평균에 누적.
        #   cap 마다 early-return 게이트(seq_len < cap)가 남기는 population 이 달라
        #   running-mean 곡선이 갈린다. 모든 cap 런을 동일 하한(=가장 큰 cap)으로 맞추면
        #   동일 population 을 평가 → 곡선이 겹친다. 누적/로그만 막을 뿐 결정엔 영향 없음.
        seq_len_full = L + int(getattr(self, 'window_size', 0))
        min_len      = int(getattr(self, 'sg_spread_log_min_len', 0))
        if seq_len_full >= min_len:
            _spread_accumulate(getattr(self, 'cur_dataset', '?'),
                               spread_norm, spread_raw,
                               do_log=(self.layer_idx == 0), seq_len=seq_len_full)
            # 레이어별 프로파일 (매 레이어 누적 — depth 신호 확인용)
            _spread_layer_accumulate(getattr(self, 'cur_dataset', '?'),
                                     int(getattr(self, 'layer_idx', 0)), spread_norm,
                                     do_log=(self.layer_idx == 0))
            # layer-relative baseline 갱신 (전 입력·전 데이터셋). probe 면 주기적 저장.
            _spread_baseline_update(getattr(self, 'layer_idx', 0), spread_norm)
            _bpath = getattr(self, 'spread_baseline_path', None)
            if _bpath and self.layer_idx == 0 and _SPREAD_BASELINE.get(0, [0, 0])[1] % 50 == 0:
                _spread_baseline_save(_bpath)
        if getattr(self, 'layer_idx', 0) == 0:
            kept = "logged" if seq_len_full >= min_len else "skipped"
            print(f"[spread] ds={getattr(self,'cur_dataset','?')} "
                  f"seq_len={seq_len_full} (min_len={min_len}, {kept}) "
                  f"spread_norm={spread_norm:.3f} raw={spread_raw:.3f} → 높을수록 per-head 유리")
        return spread_norm

    def _layer_baseline(self):
        """layer-relative baseline mean. spread_baseline_path 를 1회만 로드 시도(hot path 회피).
           준비 안 됐으면 None → 절대임계 fallback."""
        if not getattr(self, '_baseline_tried', False):
            self._baseline_tried = True
            path = getattr(self, 'spread_baseline_path', None)
            if path and _SPREAD_BASELINE_LOADED is None and os.path.exists(path):
                _spread_baseline_load(path)
        return _spread_baseline_mean(int(getattr(self, 'layer_idx', 0)), _SPREAD_WARMUP)

    def _decide_share(self, spread_norm):
        """share(True=shared, False=per-head). auto_share off → 수동(seedgrow_perhead).
           on → (spread − ref) ≤ thr 로 결정. layer-relative 준비 시 ref=baseline·thr=sg_rel_thresh,
           아니면 ref=0·thr=sg_div_thresh (절대)."""
        if not bool(getattr(self, 'sg_auto_share', False)):
            return not bool(getattr(self, 'seedgrow_perhead', False))
        ref, thr = 0.0, float(getattr(self, 'sg_div_thresh', 0.35))          # 절대(기본)
        if bool(getattr(self, 'sg_layer_relative', False)):
            base = self._layer_baseline()
            if base is not None:
                ref, thr = base, float(getattr(self, 'sg_rel_thresh', 0.0))  # layer-relative
        share = (spread_norm - ref) <= thr
        if int(getattr(self, 'layer_idx', 0)) == 0:
            print(f"[auto-share:{'rel' if ref else 'abs'}] spread={spread_norm:.3f} "
                  f"ref={ref:.3f} thr={thr} → {'shared' if share else 'per-head'}")
        return share

    def _perhead_topk_idx(self, score_h, B, L):
        """per-head top-k (update_kv_LAQ 동일): 각 q-head 가 자기 pooled score 로 독립 top-B.
           qh 개 distinct 선택 → coverage 최대. 고-spread(coverage 필요) 입력의 라우팅 타깃(B)."""
        if self.pooling == 'avgpool':
            attn_cache = F.avg_pool1d(score_h, kernel_size=self.kernel_size,
                                      padding=self.kernel_size // 2, stride=1)
        else:
            attn_cache = F.max_pool1d(score_h, kernel_size=self.kernel_size,
                                      padding=self.kernel_size // 2, stride=1)
        return attn_cache[..., :L].topk(B, dim=-1).indices                   # [bsz, qh, B] per-head

    # ================================================================
    # get_graph_seedgrow_v2_indices: AdaptiveChunkKVCluster._pergroup_select 방식 적용
    # tau>=1: pooling → per-head top-k (v1과 동일)
    # tau<1:  per-kv-group seedgrow (G개 q-head 평균 → kvh 독립 seedgrow → expand)
    # ================================================================
    def get_graph_seedgrow_v2_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None
    ):
        import numpy as np
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        tau   = float(self.grow_tau)
        W     = max(1, int(self.grow_max_width))

        num_kv_heads = past_key_states.shape[1]
        G  = num_q_heads // num_kv_heads                                      # num_key_value_groups
        past_key_states_exp = past_key_states.repeat_interleave(G, dim=1) if G > 1 else past_key_states

        base_query = new_query_states[..., -all_window_size:, :]
        actual_q   = base_query.shape[-2]
        non_win_k  = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v  = past_value_states_exp[:, :, :-self.window_size, :]
        L          = non_win_k.shape[-2]

        # 토큰 relevance 스코어 (attention 1회 계산)
        raw_attn = torch.matmul(
            base_query.float(), past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)
        mask      = torch.full((actual_q, actual_q), torch.finfo(torch.float32).min,
                               device=raw_attn.device, dtype=torch.float32)
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]
        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_h   = past_attn.sum(dim=-2)                                     # [bsz, qh, L]

        B          = min(self._get_pyramid_budget(self.beta_final), L)   # pyramid per-layer 예산(mean-preserving, beta_final=1→균일)
        floor_mult = float(getattr(self, 'grow_floor_mult', 1.0))
        adaptive_budget = bool(getattr(self, 'sg_adaptive_budget', False))  # no-pad: realized ≤ cap(B), cap 은 상한

        _maybe_dump_score(getattr(self, 'cur_dataset', '?'), getattr(self, 'layer_idx', 0),
                          score_h, B, self.kernel_size, self.pooling, getattr(self, 'sg_probe_b', 64))
        if not adaptive_budget:            # 고정 예산: 명목 B(=cap) 로깅. 적응이면 선택 후 realized 로깅
            _log_budget(getattr(self, 'cur_dataset', '?'), B, self.window_size,
                        do_log=(getattr(self, 'layer_idx', 0) == 0), full_len=seq_len)
        # spread: score_h 에서 직접 계산·로깅 (Stage-1 방식) → share 결정
        spread_norm = self._log_head_spread(score_h, B, num_kv_heads, G, L)
        share = self._decide_share(spread_norm)

        # adaptive chunk(W): Stage-1 indices_kv 위치 집중도 → 블록폭 자동 (분산→W=1 점, 집중→W_max 블록).
        #   span-heavy task 는 큰 블록으로 작은 예산을 커버. sg_adaptive_w 로 on.
        if indices_kv is not None and bool(getattr(self, 'sg_adaptive_w', False)) and indices_kv.shape[-1] > 0:
            W = self._estimate_adaptive_W(indices_kv, L, G, num_kv_heads, W)

        # 라우팅: not-share(고-spread, diffuse) → per-head top-k 폴백(full budget B, SnapKV식).
        #   share(저-spread, concentrated) & tau<1 → shared seedgrow(적응 예산 ≤ B 지원).
        #   sg_auto_share off 면 share=True(기본) → 적응 예산은 기존대로 항상 shared 경로.
        _log_route(getattr(self, 'cur_dataset', '?'), bool(share) and tau < 1.0,
                   do_log=(getattr(self, 'layer_idx', 0) == 0))
        if tau >= 1.0 or not share:
            final_global_idx = self._perhead_topk_idx(score_h, B, L)            # [bsz, qh, B] per-head
        else:
            widths_log = []
            # 작은 kernel pooling 복원: raw spiky score → smooth → 이웃이 seed 문턱(τ·seed) 통과
            sg_ks = max(1, self.kernel_size // 2)
            sg_ks = sg_ks if sg_ks % 2 == 1 else sg_ks + 1                     # 홀수 강제 (L+1 출력 방지)
            if self.pooling == 'avgpool':
                score_h_p = F.avg_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
            else:
                score_h_p = F.max_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
            # shared: cross-head max → 단일 seedgrow → 모든 head 공유
            tok_score = score_h_p.max(dim=1).values                           # [bsz, L]
            scn       = tok_score.detach().float().cpu().numpy()
            # 적응 예산이면 Stage-1 이 미리 계산한 B_eff 재사용(커버리지 중복 계산 회피). 없으면 Stage-2 폴백.
            pre_beff = _s2_budget_get(getattr(self, 'layer_idx', 0)) if adaptive_budget else None
            rho      = float(getattr(self, 'sg_cover_rho', 0.9))
            raw = []
            for b in range(bsz):
                if not adaptive_budget:
                    Bb = B                                                    # 고정 예산: cap
                elif pre_beff is not None:
                    Bb = int(max(1, min(pre_beff, B)))                        # 적응: Stage-1 계산값 재사용
                else:
                    Bb = compute_cover_budget(scn[b], B, rho)                 # 적응 폴백(Stage-1 값 없을 때만)
                idx_b, ww = _seedgrow_one(scn[b], Bb, tau, W, floor_mult)     # 정확히 Bb 개 반환
                widths_log += ww
                raw.append(idx_b)
            # _seedgrow_one 은 항상 정확히 Bb 반환 → bsz=1 은 패딩 불필요(stack 만, argsort 없음).
            #   bsz>1 적응(예산이 b마다 달라 ragged)일 때만 top-k 로 배치 최대 길이 맞춤(희귀 경로).
            target = max(len(x) for x in raw)
            if bsz > 1:
                for b in range(bsz):
                    if len(raw[b]) < target:
                        already = set(raw[b].tolist())
                        extra   = [i for i in np.argsort(-scn[b]) if i not in already]
                        raw[b]  = np.sort(np.concatenate(
                            [raw[b], np.array(extra[:target - len(raw[b])], dtype=np.int64)]))
            idx = torch.stack([torch.as_tensor(x, device=score_h.device, dtype=torch.long)
                               for x in raw], dim=0)                          # [bsz, target]
            final_global_idx = idx.unsqueeze(1).expand(bsz, num_q_heads, -1).contiguous()

            if widths_log:
                wl = np.array(widths_log)
                _sg_accumulate(getattr(self, 'cur_dataset', '?'),
                               float(wl.mean()), float((wl == 1).mean()),
                               len(wl), int(wl.max()),
                               do_log=(self.layer_idx == 0))

        if adaptive_budget:                # realized(선택된 context 토큰 수) 로깅 → budget/all/kv_mean = 실제 사용량
            _log_budget(getattr(self, 'cur_dataset', '?'), int(final_global_idx.shape[-1]), self.window_size,
                        do_log=(getattr(self, 'layer_idx', 0) == 0), full_len=seq_len)

        # K,V 수집 + 최근 window 결합
        f_idx_exp   = final_global_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = non_win_k.gather(2, f_idx_exp)
        final_hub_v = non_win_v.gather(2, f_idx_exp)
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len, device=score_h.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)
        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]
        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)
        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]


    # ================================================================
    # get_graph_seedgrow_v3_indices: v2 + score_h 기반 head-disagreement spread 로그
    #   목적(로그 전용): per-kv-group top-B union spread 가 trec(높음)↔QA(낮음)를
    #     가르는지 wandb per-dataset 로 검증. 선택 로직은 v2 와 동일(seedgrow_perhead/sg_agg).
    #   spread = |∪ kv-group top-B| / min(kvh·B, L),  spread_norm = (spread-1/kvh)/(1-1/kvh)
    # ================================================================
    def get_graph_seedgrow_v3_indices(
        self,
        past_key_states:       torch.Tensor,
        past_value_states_exp: torch.Tensor,
        new_query_states:      torch.Tensor,
        indices_kv=None
    ):
        import numpy as np
        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size
        tau   = float(self.grow_tau)
        W     = max(1, int(self.grow_max_width))

        num_kv_heads = past_key_states.shape[1]
        G  = num_q_heads // num_kv_heads
        past_key_states_exp = past_key_states.repeat_interleave(G, dim=1) if G > 1 else past_key_states

        base_query = new_query_states[..., -all_window_size:, :]
        actual_q   = base_query.shape[-2]
        non_win_k  = past_key_states_exp[:, :, :-self.window_size, :]
        non_win_v  = past_value_states_exp[:, :, :-self.window_size, :]
        L          = non_win_k.shape[-2]

        # 토큰 relevance 스코어 (attention 1회 계산)
        raw_attn = torch.matmul(
            base_query.float(), past_key_states_exp.float().transpose(2, 3)
        ) / math.sqrt(head_dim)
        mask      = torch.full((actual_q, actual_q), torch.finfo(torch.float32).min,
                               device=raw_attn.device, dtype=torch.float32)
        mask_cond = torch.arange(actual_q, device=raw_attn.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(actual_q, 1), 0)
        raw_attn[:, :, -actual_q:, -actual_q:] += mask[None, None]
        attn_prob = F.softmax(raw_attn, dim=-1)
        past_attn = attn_prob[:, :, -all_window_size:, :-self.window_size]
        score_h   = past_attn.sum(dim=-2)                                     # [bsz, qh, L]

        B          = min(self._get_pyramid_budget(self.beta_final), L)   # pyramid per-layer 예산(mean-preserving, beta_final=1→균일)
        floor_mult = float(getattr(self, 'grow_floor_mult', 1.0))

        # 작은 kernel pooling (v2 와 동일)
        sg_ks = max(1, self.kernel_size // 2)
        sg_ks = sg_ks if sg_ks % 2 == 1 else sg_ks + 1
        if self.pooling == 'avgpool':
            score_h_p = F.avg_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]
        else:
            score_h_p = F.max_pool1d(score_h, kernel_size=sg_ks, padding=sg_ks // 2, stride=1)[..., :L]

        _log_budget(getattr(self, 'cur_dataset', '?'), B, self.window_size,
                    do_log=(getattr(self, 'layer_idx', 0) == 0), full_len=seq_len)
        # spread: score_h 에서 직접 계산·로깅 (Stage-1 방식)
        spread_norm = self._log_head_spread(score_h, B, num_kv_heads, G, L)

        if indices_kv is not None and bool(getattr(self, 'sg_adaptive_w', False)) and indices_kv.shape[-1] > 0:
            W = self._estimate_adaptive_W(indices_kv, L, G, num_kv_heads, W)

        share = self._decide_share(spread_norm)
        agg   = str(getattr(self, 'sg_agg', 'max'))

        # tau≥1 또는 not-share(고-spread) → per-head top-k. share & tau<1 → shared seedgrow(denoise).
        if tau >= 1.0 or not share:
            final_global_idx = self._perhead_topk_idx(score_h, B, L)
        else:
            widths_log = []
            tok_score = (score_h_p.max(dim=1).values if agg == 'max'
                         else score_h_p.mean(dim=1))                           # [bsz, L]
            scn       = tok_score.detach().float().cpu().numpy()
            idx_list  = []
            for b in range(bsz):
                idx_b, ww = _seedgrow_one(scn[b], B, tau, W, floor_mult)
                widths_log += ww
                if len(idx_b) < B:
                    already = set(idx_b.tolist())
                    extra   = [i for i in np.argsort(-scn[b]) if i not in already]
                    idx_b   = np.sort(np.concatenate(
                        [idx_b, np.array(extra[:B - len(idx_b)], dtype=np.int64)]))
                idx_list.append(torch.as_tensor(idx_b[:B], device=score_h.device, dtype=torch.long))
            idx = torch.stack(idx_list, dim=0)
            final_global_idx = idx.unsqueeze(1).expand(bsz, num_q_heads, -1).contiguous()
            if widths_log:
                wl = np.array(widths_log)
                _sg_accumulate(getattr(self, 'cur_dataset', '?'),
                               float(wl.mean()), float((wl == 1).mean()),
                               len(wl), int(wl.max()),
                               do_log=(self.layer_idx == 0))

        # K,V 수집 + 최근 window 결합
        f_idx_exp   = final_global_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        final_hub_k = non_win_k.gather(2, f_idx_exp)
        final_hub_v = non_win_v.gather(2, f_idx_exp)
        recent_indices = torch.arange(
            seq_len - self.window_size, seq_len, device=score_h.device, dtype=torch.long
        ).view(1, 1, -1).expand(bsz, num_q_heads, -1)
        final_indices  = torch.cat([final_global_idx, recent_indices], dim=-1)
        recent_k = past_key_states_exp[:, :, -self.window_size:, :]
        recent_v = past_value_states_exp[:, :, -self.window_size:, :]
        final_branch_k = torch.cat([final_hub_k, recent_k], dim=2)
        final_branch_v = torch.cat([final_hub_v, recent_v], dim=2)
        return [("curr_graph_fusion", final_indices, final_branch_k, final_branch_v)]


    def auto_route_and_build(self, past_key_states, past_value_states,
                          new_query_states, overlap_threshold=0.85, indices_kv=None):

        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        seq_len         = past_key_states.shape[-2]
        all_window_size = self.window_size + self.lookahead_size

        if getattr(self, 'layer_idx', 0) == 0:
            print(f"[auto_route] gm={self.graph_method} seq_len={seq_len} "
                  f"maxcap={self.max_capacity_prompt} early_ret={seq_len < self.max_capacity_prompt}")

        if seq_len < self.max_capacity_prompt:
            return None, past_key_states, past_value_states

        num_kv_heads = past_key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads
        if num_key_value_groups > 1:
            past_value_states_exp = past_value_states.repeat_interleave(num_key_value_groups, dim=1)
        else:
            past_value_states_exp = past_value_states

        if self.graph_method == 'snapkv':
            # v7: 고정 budget + union 재랭크 (snapkv 방식)
            diverse_results = self.get_graph_v7_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )
        elif self.graph_method == 'pyramid':
            # v8 (pyramid): voting + pyramidkv budget + Stage-1 우선 보존 + 비중복 voting concat
            diverse_results = self.get_graph_v8_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )
        elif self.graph_method == 'retrieval':
            # 방향1: chunk 단위 retrieval (연속 블록 paging, lookahead query 로 prefetch)
            diverse_results = self.get_graph_retrieval_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )
        elif self.graph_method == 'seedgrow_v1':
            # 방법 A: budget 내 가변 chunk (seed + density-grow)
            diverse_results = self.get_graph_seedgrow_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )
        elif self.graph_method == 'seedgrow_v2':
            # 방법 B: per-kv-group seedgrow (AdaptiveChunkKVCluster._pergroup_select 방식)
            diverse_results = self.get_graph_seedgrow_v2_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )
        elif self.graph_method == 'seedgrow_v3':
            # 방법 B + head-disagreement spread 로그 (shared↔per-head 전환 신호 검증)
            diverse_results = self.get_graph_seedgrow_v3_indices(
                past_key_states, past_value_states_exp, new_query_states, indices_kv
            )

        # ---------------------------------------------------------------
        # 2. 전략마다 독립적으로 트리에 Branch 삽입
        # ---------------------------------------------------------------
        for strategy_name, final_indices, final_branch_k, final_branch_v in diverse_results:

            current_parent = self.tree_root
            leaf_node      = None
            is_new_branch  = False
            new_branch_id  = f"AutoBranch_{strategy_name}_{self.branch_counter}"

            # 👑 오버랩 sliding window 설정
            # chunk_size: 각 청크의 크기
            # stride:     청크 시작점 간격 (stride < chunk_size → 오버랩 발생)
            chunk_size = math.ceil(self.max_capacity_prompt / self.lookahead_size)
            #overlap    = chunk_size // 16                        # 50% 오버랩
            overlap     = 0
            stride     = chunk_size - overlap                   # 실제 이동 간격

            # 청크 시작 인덱스 목록 생성
            # 마지막 청크가 max_capacity_prompt를 넘지 않도록
            chunk_starts = []
            start = 0
            while start + chunk_size <= self.max_capacity_prompt:
                chunk_starts.append(start)
                start += stride
            # 마지막 구간 커버 (끝까지 포함)
            if chunk_starts[-1] + chunk_size < self.max_capacity_prompt:
                chunk_starts.append(self.max_capacity_prompt - chunk_size)

            for i, start_idx in enumerate(chunk_starts):
                end_idx = min(start_idx + chunk_size, self.max_capacity_prompt)

                k_chunk   = final_branch_k[..., start_idx:end_idx, :]
                v_chunk   = final_branch_v[..., start_idx:end_idx, :]
                idx_chunk = final_indices[...,  start_idx:end_idx]

                best_match_child, best_overlap = None, 0.0

                for _, child_node in current_parent.children.items():

                    # chunk 크기가 다를 수 있으므로 min 크기로 맞춤
                    min_len    = min(k_chunk.shape[-2], child_node.key_states.shape[-2])
                    k_a        = k_chunk[..., :min_len, :]
                    k_b        = child_node.key_states[..., :min_len, :]

                    dot        = (k_a * k_b).sum(dim=-1)              # [bsz, h, min_len]
                    norm_a     = k_a.norm(dim=-1).clamp(min=1e-8)
                    norm_b     = k_b.norm(dim=-1).clamp(min=1e-8)
                    cosine_sim = dot / (norm_a * norm_b)              # [bsz, h, min_len]

                    overlap_ratio = cosine_sim.mean().item()

                    if overlap_ratio > best_overlap:
                        best_overlap, best_match_child = overlap_ratio, child_node

                if best_match_child is not None and best_overlap >= overlap_threshold:
                    current_parent = best_match_child
                    leaf_node      = current_parent
                else:
                    is_new_branch = True
                    node_id       = f"{new_branch_id}_chunk_{i}_s{start_idx}_e{end_idx}"
                    new_node      = KVTreeNode(k_chunk, v_chunk, idx_chunk, node_id, parent=current_parent)
                    current_parent.add_child(node_id, new_node)
                    current_parent = new_node
                    leaf_node      = new_node

            if is_new_branch:
                leaf_node.state_id = new_branch_id
                self.leaf_pool[new_branch_id] = leaf_node
                self.branch_counter += 1
        # ---------------------------------------------------------------
        # 3. 모든 전략의 Branch가 트리에 쌓인 후 → BEST KV Retrieval
        # ---------------------------------------------------------------
        
        return strategy_name, final_branch_k, final_branch_v
        # best_id, best_128_k, best_128_v = self.retrieve_best_128_kv_optimized(new_query_states)
        # return best_id, best_128_k, best_128_v


    # =========================================================================
    # 👑 1. 역추적 복원 메서드 (Leaf -> Root)
    # =========================================================================
    def reconstruct_128_kv(self, leaf_node):
        """ 트리의 끝단(Leaf)에서부터 부모를 타고 올라가며 조각난 KV를 128개로 합칩니다. """
        nodes = []
        curr = leaf_node
        
        # 👑 curr.parent를 타고 올라가되, "ROOT" 노드를 만나기 전까지만 수집합니다.
        while curr is not None and curr.node_id != "ROOT":
            nodes.append(curr)
            curr = curr.parent
            
        nodes.reverse() # [chunk_0, chunk_1, ... chunk_7] 순서로 정렬
        
        # 더미 루트가 제외되었으므로 에러 없이 깔끔하게 텐서가 조립됩니다.
        full_k = torch.cat([n.key_states for n in nodes], dim=-2)
        full_v = torch.cat([n.value_states for n in nodes], dim=-2)
        return full_k, full_v


    def retrieve_best_128_kv_optimized(self, new_query_states):

        if not self.leaf_pool:
            raise ValueError("현재 트리 캐시에 저장된 Branch가 없습니다.")

        bsz, num_q_heads, q_len, head_dim = new_query_states.shape
        all_window_size = self.window_size + self.lookahead_size

        # ---------------------------------------------------------------
        # 👑 [개선 1] Query Slicing 안전성 확보
        # 디코딩 시 q_len(예: 16)이 all_window_size보다 작을 수 있으므로 방어
        # ---------------------------------------------------------------
        slice_len = min(q_len, all_window_size)
        score_query = new_query_states[:, :, -slice_len:, :]
        # shape: [bsz, h, slice_len, d]

        # ---------------------------------------------------------------
        # 👑 [개선 2] GQA 그룹 수 사전 계산 (DFS 반복 연산 최소화)
        # Leaf 풀에서 샘플 노드를 하나 꺼내어 KV 헤드 수를 확인합니다.
        # ---------------------------------------------------------------
        sample_node = next(iter(self.leaf_pool.values()))
        num_kv_heads = sample_node.key_states.shape[1]
        num_key_value_groups = num_q_heads // num_kv_heads

        # ---------------------------------------------------------------
        # [채점 로직] Entropy 기반 집중도 평가
        # ---------------------------------------------------------------
        def score_chunk(query, chunk_k):
            # 💡 1. GQA 대응: KV 헤드 확장
            if num_key_value_groups > 1:
                chunk_k_exp = chunk_k.repeat_interleave(num_key_value_groups, dim=1)
            else:
                chunk_k_exp = chunk_k

            attn_w = torch.matmul(query, chunk_k_exp.transpose(-2, -1)) / math.sqrt(head_dim)
            attn_w = F.softmax(attn_w, dim=-1)

            # 💡 2. FP16 언더플로우 방지 (FP32 캐스팅)
            attn_w_fp32 = attn_w.to(torch.float32)
            
            # 집중도: 분포가 날카로울수록(낮은 entropy) 이 청크가 query와 잘 맞음
            entropy = -(attn_w_fp32 * (attn_w_fp32 + 1e-9).log()).sum(dim=-1)
            
            return -entropy.mean().item() # 낮은 entropy = 높은 점수

        # ---------------------------------------------------------------
        # [DFS 탐색] 청크별 점수 합산 정규화
        # ---------------------------------------------------------------
        def dfs_compute_scores(node, cumulative_score, depth):
            if node.node_id != "ROOT":
                chunk_score      = score_chunk(score_query, node.key_states)
                cumulative_score = cumulative_score + chunk_score

            if not node.children:
                avg_score = cumulative_score / max(depth, 1)
                return [(node, avg_score)]

            leaf_scores = []
            for child in node.children.values():
                leaf_scores.extend(dfs_compute_scores(child, cumulative_score, depth + 1))
            return leaf_scores

        all_leaf_scores = dfs_compute_scores(self.tree_root, 0.0, 0)

        # ---------------------------------------------------------------
        # 최적 Leaf 선정 및 반환
        # ---------------------------------------------------------------
        best_leaf  = max(all_leaf_scores, key=lambda x: x[1])[0]

        if hasattr(best_leaf, 'state_id'):
            best_state_id = best_leaf.state_id
            print(f"   ┗ ✅ [O(1) 직접 참조] state_id: '{best_state_id}'")
        else:
            best_state_id = next(
                sid for sid, node in self.leaf_pool.items() if node == best_leaf
            )
            print(f"   ┗ ✅ [O(N) fallback] state_id: '{best_state_id}'")

        self.current_id = best_state_id
        best_128_k, best_128_v = self.reconstruct_128_kv(best_leaf)
        
        return best_state_id, best_128_k, best_128_v

# ---------------------------------------------------------
# 3. Main 시뮬레이션
# ---------------------------------------------------------
def main():
    bsz, num_heads, head_dim = 1, 8, 64
    past_seq_len = 1000  
    
    # 1. 트리 캐시 매니저 초기화 (내부에 Dummy "ROOT" 가 있다고 가정)
    tree_cache = AutonomousLookaheadTreeKVCache(window_size=32, lookahead_size=8, max_capacity_prompt=128)
    
    # 2. 공통 과거 KV 데이터 (거대한 프롬프트)
    past_k = torch.randn(bsz, num_heads, past_seq_len, head_dim)
    past_v = torch.randn(bsz, num_heads, past_seq_len, head_dim)

    # ---------------------------------------------------------
    # [상황 1] 완전히 새로운 요청들이 들어와 트리가 자라나는 과정 (Building & Branching)
    # ---------------------------------------------------------
    print("=== 1️⃣ 다양한 문맥의 Query 입력 (자동 라우팅 및 트리 분기) ===")
    
    # 나중에 재사용 테스트를 위해 첫 번째 쿼리는 변수에 따로 저장해 둡니다.
    first_query = torch.randn(bsz, num_heads, 40, head_dim)
    
    print("\n[요청 A] 첫 번째 유저 요청 도착 (예: 요약해줘)")
    # 캐시가 비어있으므로 무조건 트리를 새로 개척합니다.
    state_id_0, _, _ = tree_cache.auto_route_and_build(past_k, past_v, first_query, overlap_threshold=0.85)
    print(f"📦 처리 완료 -> 최종 매핑된 캐시 ID: [{state_id_0}]\n")

    print("[요청 B, C] 전혀 다른 주제의 추가 요청 도착 (예: 번역, 코딩)")
    # 랜덤 텐서이므로 인덱스가 겹칠 확률이 낮아, 새로운 가지(Branch)를 뻗어나갑니다.
    for i in range(1, 3):
        dummy_query = torch.randn(bsz, num_heads, 40, head_dim)
        state_id, _, _ = tree_cache.auto_route_and_build(past_k, past_v, dummy_query, overlap_threshold=0.85)
        print(f"📦 처리 완료 -> 최종 매핑된 캐시 ID: [{state_id}]\n")


    # ---------------------------------------------------------
    # [상황 2] 기존 캐시와 매칭되는 요청 발생 (100% Reuse & Retrieval)
    # ---------------------------------------------------------
    print("\n=== 2️⃣ 기존 문맥과 매우 유사한 유저 요청 발생 (캐시 재사용/Retrieval) ===")
    
    # 1번 쿼리와 매우 유사한(노이즈만 아주 살짝 낀) 새로운 쿼리 생성
    # -> 모델이 과거를 채점했을 때 Top-K 인덱스가 동일하게 추출되도록 유도함!
    similar_query = first_query + (0.001 * torch.randn_like(first_query))
    
    # auto_route_and_build를 그대로 호출합니다!
    # 내부적으로 트리를 타고 내려가며 "어? 인덱스가 아까 만든 state_id_0이랑 완전 똑같네?" 라고 판단하여 재사용합니다.
    best_id, retrieved_128_k, retrieved_128_v = tree_cache.auto_route_and_build(
        past_key_states=past_k, 
        past_value_states=past_v, 
        new_query_states=similar_query, 
        overlap_threshold=0.85
    )

    # ---------------------------------------------------------
    # 결과 확인
    # ---------------------------------------------------------
    print("\n=== 🚀 최종 디코딩 엔진으로 전달될 KV 데이터 ===")
    print(f"선택된 캐시 ID: {best_id}")
    
    if best_id == state_id_0:
        print("🎉 완벽합니다! 트리 시스템이 첫 번째로 만들었던 캐시를 정확히 찾아내어 연산 없이 100% 재사용(Reuse) 했습니다!")
    else:
        print("⚠️ 새로운 Branch가 생성되었습니다.")

    print(f"반환된 Key Shape: {retrieved_128_k.shape} (디코딩 즉시 투입 가능!)")
    print(f"반환된 Val Shape: {retrieved_128_v.shape} (디코딩 즉시 투입 가능!)")

if __name__ == "__main__":
    main()