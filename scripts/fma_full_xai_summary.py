"""Assemble matched-model explanations and their numerical diagnostics."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.fma.common import load_json, write_json


def compare(left, right, left_ok, right_ok, fraction):
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("Both explanations must cover the same input cells")
    if a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"status":"failed_or_nonfinite"}
    if not left_ok or not right_ok:
        return {"status":"nonconverged"}
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return {"status":"constant"}
    n = max(1, int(round(len(a)*fraction)))
    # Stable sorting gives identical tie policy for both arrays.
    top_a = np.argsort(-np.abs(a),kind="stable")[:n]
    top_b = np.argsort(-np.abs(b),kind="stable")[:n]
    return {"status":"completed", "pearson":float(np.corrcoef(a,b)[0,1]),
            "top_overlap":float(len(np.intersect1d(top_a,top_b))/n), "compared_cells":len(a), "top_n":n}


def compact_stability(rows):
    records = []
    table = pd.DataFrame(rows)
    if table.empty:
        return records
    for key, group in table.groupby(["method","dimension","condition"]):
        ok = group[group.status == "completed"]
        records.append({"method":key[0], "dimension":key[1], "condition":key[2], "attempted":len(group),
                        "accepted":len(ok), "mean_pearson":float(ok.pearson.mean()) if len(ok) else None,
                        "mean_top_overlap":float(ok.top_overlap.mean()) if len(ok) else None})
    return records


def aggregate(out, cases, seeds, policy):
    selection = load_json(out / "selection.json")
    diag, pairs, deletion, randomization, failures = [], [], [], [], []
    trees = {}
    for seed in seeds:
        directory = out / f"tree-s{seed}"
        with np.load(directory / "attributions.npz", allow_pickle=False) as scores:
            trees[seed] = {tid:(v,ok) for tid,v,ok in zip(scores["track_id"],scores["values"],scores["converged"])}
        for row in pd.read_csv(directory / "diagnostics.csv").itertuples(index=False):
            diag.append({"track_id":row.track_id, "seed":seed, "method":"tree-shap", "status":"completed",
                         "converged":row.converged, "delta":row.delta})
    def add_pair(tid, method, dimension, condition, a, b, ok_a, ok_b, label_a, label_b):
        metric = compare(a,b,ok_a,ok_b,policy["top_fraction"]) if a is not None and b is not None else {"status":"failed"}
        pairs.append(dict(track_id=tid, method=method, dimension=dimension, condition=condition,
                          left=label_a, right=label_b, **metric))
    for row in cases.itertuples(index=False):
        tid = row.track_id
        scores_by_seed = {}
        for seed in seeds:
            directory = out / f"fusion-s{seed}" / str(tid)
            meta = load_json(directory / "explanations.json")
            results = meta["results"]
            values = {}
            with np.load(directory / "arrays.npz", allow_pickle=False) as scores:
                mask = scores["mask"]
                for name, result in results.items():
                    ok = result["status"] == "completed"
                    values[name] = (None, False)
                    if ok:
                        array = scores[name + "_values"]
                        values[name] = (array[:,mask].copy() if array.ndim == 2 else array.copy(),result.get("converged", True))
                    diag.append(dict(track_id=tid, seed=seed, method=name, status=result["status"],
                                     primary_ig=(name == meta["primary_ig"]), converged=result.get("converged"),
                                     delta=result.get("delta"), all_zero=result.get("all_zero"),
                                     seconds=result.get("seconds"), error=result.get("error")))
                    validation = result.get("validation",{})
                    for key, check in validation.items():
                        if check.get("status") != "completed":
                            failures.append({"track_id":tid,"seed":seed,"method":name,"check":key,**check})
                    for baseline, error in validation.get("deletion",{}).get("baseline_errors",{}).items():
                        failures.append({"track_id":tid,"seed":seed,"method":name,"check":"deletion baseline","baseline":baseline,"error":error})
                    for item in validation.get("deletion",{}).get("rows",[]):
                        record = {k:v for k,v in item.items() if k!="random_effects"}
                        deletion.append(dict(track_id=tid,seed=seed,method=name,**record))
                    for stage, metrics in validation.get("randomization",{}).get("comparisons",{}).items():
                        randomization.append(dict(track_id=tid,seed=seed,method=name,stage=stage,**metrics))
            scores_by_seed[seed] = values
        for left,right in combinations(seeds,2):
            av, ao = trees[left][tid]
            bv, bo = trees[right][tid]
            add_pair(tid,"tree-shap","model_seed","fixed train background",av,bv,ao,bo,left,right)
            for method in ("group-shap","gradcam",f"ig-silence-{policy['ig_steps'][0]}"):
                av,ao = scores_by_seed[left][method]
                bv,bo = scores_by_seed[right][method]
                add_pair(tid,method,"model_seed","same XAI settings",av,bv,ao,bo,left,right)
        ref = scores_by_seed[policy["reference_seed"]]
        for steps in policy["ig_steps"]:
            a,ok_a = ref[f"ig-silence-{steps}"]
            b,ok_b = ref[f"ig-train_mean-{steps}"]
            add_pair(tid,"ig","baseline",f"steps={steps}",a,b,ok_a,ok_b,"silence","train_mean")
        for baseline in policy["ig_baselines"]:
            low,high = policy["ig_steps"]
            a,ok_a = ref[f"ig-{baseline}-{low}"]
            b,ok_b = ref[f"ig-{baseline}-{high}"]
            add_pair(tid,"ig","steps",f"baseline={baseline}",a,b,ok_a,ok_b,low,high)
    diagnostic = pd.DataFrame(diag)
    diagnostic.to_csv(out / "diagnostics.csv",index=False)
    pd.DataFrame(pairs).to_csv(out / "stability-pairs.csv",index=False)
    comparison = compact_stability(pairs)
    pd.DataFrame(comparison).to_csv(out / "stability-summary.csv",index=False)
    pd.DataFrame(deletion).to_csv(out / "deletion.csv",index=False)
    pd.DataFrame(randomization).to_csv(out / "randomization.csv",index=False)
    write_json(out / "validation-errors.json", failures)
    checks = pd.DataFrame(deletion)
    if not checks.empty:
        checks = checks.loc[checks.status.eq("completed")].copy()
    if len(checks):
        checks["top_gt_random"] = checks.top_effect > checks.random_mean
        checks["top_gt_low"] = checks.top_effect > checks.low_effect
        checks["method"] = checks.method.map(lambda k: "ig" if k.startswith("ig-") else k)
        checks.groupby(["method","scope","baseline","fraction"]).agg(
            n=("track_id","count"),mean_top=("top_effect","mean"),mean_random=("random_mean","mean"),
            mean_low=("low_effect","mean"),fraction_top_gt_random=("top_gt_random","mean"),
            fraction_top_gt_low=("top_gt_low","mean")).to_csv(out / "deletion-summary.csv")
    rand = pd.DataFrame(randomization)
    rand_ok = rand.loc[rand.status.eq("completed")].copy() if len(rand) else rand
    if len(rand_ok):
        rand_ok["method"] = rand_ok.method.map(lambda k: "ig" if k.startswith("ig-") else k)
        rand_ok.groupby(["method","stage"]).agg(n=("track_id","count"),mean_pearson=("pearson","mean"),
            mean_top_overlap=("top_10_percent_overlap","mean")).to_csv(out / "randomization-summary.csv")
    missing_computation = bool(failures or diagnostic.status.ne("completed").any())
    summary = {"status":"partial" if missing_computation else "complete", "split":selection["split"], "policy_sha256":selection["policy_sha256"],
               "tree_family":selection["tree_family"], "seeds":seeds, "representatives":len(cases),
               "tree_population_n":len(trees[policy["reference_seed"]]),
               "completed_explanations":int(diagnostic.status.eq("completed").sum()),
               "failed_explanations":int(diagnostic.status.ne("completed").sum()),
               "nonconverged_explanations":int(diagnostic.converged.eq(False).sum()),
               "zero_gradcam":int(diagnostic.all_zero.eq(True).sum()),
               "per_seed":{str(seed):{"tree_tracks":len(trees[seed]),"fusion_tracks":len(cases),
                            "attempted":int((diagnostic.seed == seed).sum()),
                            "completed":int(((diagnostic.seed == seed) & diagnostic.status.eq("completed")).sum())}
                           for seed in seeds},
               "validation_error_count":len(failures), "deletion_completed_rows":len(checks),
               "randomization_defined_rows":len(rand_ok), "stability":comparison}
    cases.to_csv(out / "representatives.csv",index=False)
    if selection["split"] == "test" and summary["status"] == "complete":
        write_report(out, cases, summary)
    write_json(out / "summary.json",summary)
    print(f"Explanation study completed for {selection['split']}: {out / 'summary.json'}",flush=True)
    return summary


def write_report(out, cases, report):
    def num(value):
        return "정의되지 않음" if value is None else f"{value:.3f}"
    lines = ["# FMA 설명 안정성과 대표 사례", "",
        f"전체 학습 모델의 test 설명 집계를 완료했다. 선정한 트리는 {report['tree_family']}이며 주 seed의 설명 표본은 {report['tree_population_n']}곡이다. 결합 모델은 동일한 대표 {report['representatives']}곡에 세 seed의 설명을 계산했다.", "",
        "각 seed에 동일한 training background를 적용했다. TreeSHAP은 200곡, 결합 그룹 Shapley는 그중 앞의 32곡과 32쌍의 정방향·역방향 순열을 사용했다. 결합 모델의 정형 기여는 오디오를 고정하고, Grad-CAM과 IG는 T148과 장르를 고정했다.", "",
        f"설명 계산 성공 {report['completed_explanations']}건, 계산 실패 {report['failed_explanations']}건, 수치 합 검사를 통과하지 못한 설명 {report['nonconverged_explanations']}건, 0인 Grad-CAM {report['zero_gradcam']}건을 기록했다. 가림 대조가 정의된 행은 {report['deletion_completed_rows']}개, 재초기화 지도 비교가 정의된 행은 {report['randomization_defined_rows']}개다.", "",
        "## 안정성", "",
        "같은 곡과 유효 셀에서 부호를 보존한 Pearson 상관과 절대 기여 상위 10%의 겹침률을 계산했다. 허용 오차를 넘은 설명과 상수 지도는 유효 쌍 평균에서 제외했다. 분모와 원인별 상태는 stability-pairs.csv에 남겼다. 모델 seed 비교는 배경·순열·IG baseline·steps를 고정했다.", "",
        "| 방법 | 변경 항목 | 고정 조건 | 유효/시도 | 평균 상관 | 평균 상위 겹침 |",
        "|---|---|---|---:|---:|---:|"]
    for r in report["stability"]:
        lines.append(f"| {r['method']} | {r['dimension']} | {r['condition']} | {r['accepted']}/{r['attempted']} | {num(r['mean_pearson'])} | {num(r['mean_top_overlap'])} |")
    lines += ["","## 대표곡", "",
        "학습 청취수 사분위와 장르별 층을 순환해 설명 표본을 구성했다. 그 안에서 seed 42 결합 모델의 절대 로그 오차가 가장 큰 4곡과 나머지 층화 순서의 8곡을 선정했다. 큰 오차와 드문 장르를 의도적으로 포함하므로 표의 평균은 전체 test 분포를 대표하지 않는다.", "",
        "| track ID | 장르 | 청취수 사분위 | 선정 이유 | 절대 로그 오차 |","|---:|---|---:|---|---:|"]
    for r in cases.itertuples(index=False):
        label = "큰 오차" if r.case == "large_absolute_error" else "층화 순서"
        lines.append(f"| {r.track_id} | {r.genre} | {r.listen_bin} | {label} | {r.abs_error_log:.3f} |")
    lines += ["","곡별 지도와 수치 기여는 로컬 결과 디렉터리의 seed/track ID별 arrays.npz에 있다. 설명 버전·모델 hash·조건·기준값·수렴 오차는 같은 디렉터리의 explanations.json에 있다. 가림 효과와 재초기화 비교의 방법별 결과는 deletion-summary.csv와 randomization-summary.csv에서 확인한다.", "",
              "실행 규칙과 명령은 [설명 실험 프로토콜](fma-explanation-protocol.md)에 기록했다.", ""]
    Path("docs/next-version/fma-explanation-results.md").write_text("\n".join(lines), encoding="utf-8")
