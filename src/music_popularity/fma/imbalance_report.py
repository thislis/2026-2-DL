"""Evaluate all FMA genre imbalance conditions on complete validation and test splits."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .evaluation import _artist_groups


CONDITION_NAMES = {
    1: "기준선",
    2: "이상치 제거",
    3: "가중 샘플링",
    4: "장르별 상한",
    5: "이상치 제거 + 가중 샘플링",
    6: "이상치 제거 + 상한",
    7: "가중 샘플링 + 상한",
    8: "세 방법 모두",
}
METHODS = {
    "outliers": ("이상치 제거", ((1, 2), (3, 5), (4, 6), (7, 8))),
    "sampling": ("가중 샘플링", ((1, 3), (2, 5), (4, 7), (6, 8))),
    "cap": ("장르별 상한", ((1, 4), (2, 6), (3, 7), (5, 8))),
}
SPLIT_NAMES = {"validation": "검증", "test": "테스트"}
GRADES = np.arange(1, 10)
IDENTITY_COLUMNS = ["artist_id", "genre", "actual_grade"]


def _validated_splits(predictions, *, regression=False, split_references=None):
    keys = ["seed", "split", "condition", "track_id"]
    compare_tasks = split_references is not None
    identity_columns = IDENTITY_COLUMNS + (["listens"] if compare_tasks or regression else [])
    prediction_columns = ["predicted_log_listens", "predicted_listens"] if regression else ["predicted_grade"]
    columns = keys + identity_columns + prediction_columns
    missing = set(columns) - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction columns are missing: {sorted(missing)}")
    predictions = predictions[columns].copy()
    required = [column for column in columns if column != "artist_id"]
    if predictions.empty or predictions[required].isna().any().any():
        raise ValueError("Predictions must be nonempty with complete track, label and condition fields")
    if predictions.duplicated(keys).any():
        raise ValueError("A track has duplicate predictions for a seed, split and condition")
    if (set(predictions.split) != set(SPLIT_NAMES)
            or predictions.groupby("seed", observed=True).split.nunique().ne(len(SPLIT_NAMES)).any()):
        raise ValueError("Every seed must have both validation and test predictions")
    grade_columns = ["actual_grade"] if regression else ["actual_grade", "predicted_grade"]
    if not predictions[grade_columns].isin(GRADES).all().all():
        raise ValueError("Grades must be integers from 1 to 9")
    if "listens" in identity_columns:
        listens_columns = ["listens", *prediction_columns] if regression else ["listens"]
        try:
            values = predictions[listens_columns].to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Listen labels and predictions must be finite numbers") from exc
        if not np.isfinite(values).all():
            raise ValueError("Listen labels and predictions must be finite numbers")
        predictions[listens_columns] = values
        count_columns = ["listens", "predicted_listens"] if regression else ["listens"]
        if predictions[count_columns].lt(0).any().any():
            raise ValueError("Listen counts must be nonnegative")
    if not regression:
        grades = predictions[grade_columns].astype(np.int16)
        predictions["absolute_error"] = (grades.predicted_grade - grades.actual_grade).abs()
    artist_groups = pd.Series(_artist_groups(predictions), index=predictions.index)
    predictions["known_artist"] = artist_groups.mask(artist_groups.str.startswith("unknown_track_"))
    if compare_tasks:
        predictions["track_id"] = predictions.track_id.astype(object)
    if split_references is None:
        split_references = {}
    for (seed, split), split_frame in predictions.groupby(["seed", "split"], sort=True, observed=True):
        frames = {condition: frame.set_index("track_id").sort_index()
                  for condition, frame in split_frame.groupby("condition", observed=True)}
        if frames.keys() != CONDITION_NAMES.keys():
            raise ValueError(f"All eight conditions are required for seed {seed} and {split}")
        for condition, frame in frames.items():
            metadata = frame[identity_columns]
            if compare_tasks:
                metadata = metadata.astype(object).where(metadata.notna(), None)
            reference = split_references.setdefault(split, metadata)
            if not metadata.equals(reference):
                raise ValueError(f"Condition {condition} for seed {seed} has different {split} track IDs or metadata")
        yield seed, split, frames


def _coverage(frame):
    return {
        "tracks": len(frame),
        "artists": frame.known_artist.nunique(),
        "unknown_artist_tracks": int(frame.known_artist.isna().sum()),
    }


def _grade_metrics(frame):
    """Summarize a complete evaluation split or a genre present in that split."""
    actual9 = frame.actual_grade.eq(9)
    grade9_tracks = int(actual9.sum())
    return {
        **_coverage(frame),
        "grade_mae": frame.absolute_error.mean(),
        "macro_f1": f1_score(frame.actual_grade, frame.predicted_grade, labels=GRADES,
                             average="macro", zero_division=0),
        "grade9_tracks": grade9_tracks,
        "grade9_recall": frame.loc[actual9, "predicted_grade"].eq(9).mean() if grade9_tracks else None,
    }


def _listens_metrics(frame):
    actual = frame.listens.to_numpy()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            log_error = frame.predicted_log_listens.to_numpy() - np.log1p(actual)
            error = frame.predicted_listens.to_numpy() - actual
            absolute_error = np.abs(error)
            total_listens = actual.sum()
            return {
                **_coverage(frame),
                "rmse_log": np.sqrt(np.mean(np.square(log_error))),
                "mae_listens": absolute_error.mean(),
                "wape": absolute_error.sum() / total_listens if total_listens else None,
                "bias_listens": error.mean(),
            }
    except FloatingPointError as exc:
        raise ValueError("Listen values are too large to compute finite metrics") from exc


def _metric_tables(splits, summarize, *, genre_mae=False):
    rows, genre_rows = [], []
    for seed, split, frames in splits:
        for condition, frame in frames.items():
            row = {"seed": seed, "split": split, "condition": condition}
            groups = []
            for genre, selected in frame.groupby("genre", sort=True, observed=True):
                group = summarize(selected)
                genre_rows.append({**row, "genre": genre, "track_fraction": len(selected) / len(frame), **group})
                groups.append(group)
            row["genres"] = len(groups)
            if genre_mae:
                row["genre_macro_mae"] = np.mean([group["grade_mae"] for group in groups])
            rows.append({**row, **summarize(frame)})
    return pd.DataFrame(rows), pd.DataFrame(genre_rows)


def _effect_tables(metrics, score, improvement):
    main_rows, pair_rows = [], []
    test = metrics.loc[metrics.split.eq("test")]
    for seed, group in test.groupby("seed", sort=True):
        scores = group.set_index("condition")[score]
        for method, (_, pairs) in METHODS.items():
            differences = []
            for off, on in pairs:
                difference = scores[off] - scores[on]
                differences.append(difference)
                pair_rows.append({"seed": seed, "method": method, "off_condition": off, "on_condition": on,
                                  f"off_{score}": scores[off], f"on_{score}": scores[on],
                                  improvement: difference})
            main_rows.append({"seed": seed, "method": method, improvement: np.mean(differences)})
    return pd.DataFrame(main_rows), pd.DataFrame(pair_rows)


def _table(headers, rows):
    head = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    body = "\n".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>\n{body}\n</tbody></table></div>'


def _number(value, spec):
    return "산정 불가" if pd.isna(value) else format(value, spec)


def _effect_sections(effects, pairs, score, improvement, label):
    effect_rows = [(row.seed, METHODS[row.method][0], f"{getattr(row, improvement):+.3f}")
                   for row in effects.itertuples(index=False)]
    seed_count = effects.seed.nunique()
    if seed_count > 1:
        for method, group in effects.groupby("method", sort=False):
            effect_rows.append(("시드 평균", METHODS[method][0], f"{group[improvement].mean():+.3f}"))
    seed_note = ('단일 시드 결과에는 초기화에 따른 불확실성이 남는다.' if seed_count == 1
                 else '시드 평균은 시드별로 계산한 효과에 같은 비중을 둔다.')
    return [
        '<h3>전체 테스트의 방법별 효과</h3>',
        f'<p>나머지 두 방법을 고정한 네 쌍에서 끔 조건의 {label}에서 켬 조건의 {label}를 뺀 뒤 평균했다. '
        f'양수는 오차 감소를 뜻한다. {seed_note}</p>',
        _table(("시드", "방법", f"{label} 개선량"), effect_rows),
        '<details><summary>조건 쌍별 차이</summary>',
        _table(("시드", "방법", "끔 조건", "켬 조건", f"끔 {label}", f"켬 {label}", "개선량"),
               ((row.seed, METHODS[row.method][0], row.off_condition, row.on_condition,
                 f"{getattr(row, f'off_{score}'):.3f}", f"{getattr(row, f'on_{score}'):.3f}",
                 f"{getattr(row, improvement):+.3f}")
                for row in pairs.itertuples(index=False))),
        '</details>',
    ]


def _grade_sections(metrics, genres, effects, pairs):
    sections = [
        '<section id="stanine"><h2>스테나인 등급 예측</h2>',
        '<p>정답은 manifest의 스테나인 등급이다. 주지표는 평가곡이 있는 장르의 등급 MAE를 동일 비중으로 '
        '평균한 값이다. Macro-F1은 1~9등급의 F1을 평균한다. 실제 9등급이 없는 경우 재현율은 산정 불가로 표시한다.</p>',
        *_effect_sections(effects, pairs, "genre_macro_mae", "mae_improvement", "장르 평균 MAE"),
        '<h3>평가 지표와 곡 범위</h3>',
    ]
    for split in ("test", "validation"):
        rows = metrics.loc[metrics.split.eq(split)]
        opened = " open" if split == "test" else ""
        sections.extend([
            f'<details{opened}><summary>전체 {SPLIT_NAMES[split]}</summary>',
            _table(("시드", "조건", "장르 평균 MAE", "곡 MAE", "Macro-F1", "9등급 재현율", "실제 9등급 곡",
                    "평가곡", "장르", "아티스트"),
                   ((row.seed, f"{row.condition}. {CONDITION_NAMES[row.condition]}", f"{row.genre_macro_mae:.3f}",
                     f"{row.grade_mae:.3f}", f"{row.macro_f1:.3f}", _number(row.grade9_recall, ".2%"),
                     row.grade9_tracks, f"{row.tracks:,}", row.genres, f"{row.artists:,}")
                    for row in rows.itertuples(index=False))),
            '</details>',
        ])
    sections.append('<h3>장르별 곡과 아티스트 범위</h3>')
    for split in ("test", "validation"):
        rows = genres.loc[genres.split.eq(split)]
        sections.extend([
            f'<details><summary>전체 {SPLIT_NAMES[split]}</summary>',
            _table(("시드", "조건", "장르", "등급 MAE", "평가곡", "곡 비율", "아티스트"),
                   ((row.seed, row.condition, row.genre, f"{row.grade_mae:.3f}", f"{row.tracks:,}",
                     f"{row.track_fraction:.2%}", f"{row.artists:,}") for row in rows.itertuples(index=False))),
            '</details>',
        ])
    sections.extend([
        '<p><a href="metrics.csv">평가 지표 CSV</a> · <a href="metrics-by-genre.csv">장르별 지표 CSV</a> · '
        '<a href="factorial-effects.csv">방법별 효과 CSV</a> · <a href="factorial-pairs.csv">조건 쌍별 차이 CSV</a></p>',
        '</section>',
    ])
    return sections


def _listens_row(row):
    return (f"{row.rmse_log:.3f}", f"{row.mae_listens:,.1f}", _number(row.wape, ".2%"),
            f"{row.bias_listens:+,.1f}")


def _listens_sections(metrics, genres, effects, pairs):
    sections = [
        '<section id="listens"><h2>누적 재생 수 회귀</h2>',
        '<p>정답은 manifest의 누적 재생 수다. 전체 검증곡의 RMSE-log로 각 조건의 체크포인트를 선택하고, '
        '전체 테스트곡의 RMSE-log로 방법별 효과를 계산한다. RMSE-log는 원래 모델 출력과 '
        '<code>log1p(실제 재생 수)</code>의 차이를 사용한다. 재생 수 단위 지표에는 '
        '<code>max(0, expm1(예측값))</code>으로 환산한 값을 사용한다. 평균 편향은 예측에서 실제를 뺀 값으로 '
        '양수는 과대예측을 뜻한다. WAPE는 절대오차 합계를 실제 재생 수 합계로 나눈 비율이며 '
        '실제 합계가 0이면 산정 불가로 표시한다.</p>',
        *_effect_sections(effects, pairs, "rmse_log", "rmse_log_improvement", "RMSE-log"),
        '<h3>평가 지표와 곡 범위</h3>',
    ]
    headers = ("RMSE-log (log1p)", "MAE (회)", "WAPE", "평균 편향 (회)")
    for split in ("test", "validation"):
        rows = metrics.loc[metrics.split.eq(split)]
        opened = " open" if split == "test" else ""
        sections.extend([
            f'<details{opened}><summary>전체 {SPLIT_NAMES[split]}</summary>',
            _table(("시드", "조건", *headers, "평가곡", "장르", "아티스트"),
                   ((row.seed, f"{row.condition}. {CONDITION_NAMES[row.condition]}", *_listens_row(row),
                     f"{row.tracks:,}", row.genres, f"{row.artists:,}") for row in rows.itertuples(index=False))),
            '</details>',
        ])
    sections.append('<h3>장르별 평가 지표</h3>')
    for split in ("test", "validation"):
        rows = genres.loc[genres.split.eq(split)]
        sections.extend([
            f'<details><summary>전체 {SPLIT_NAMES[split]}</summary>',
            _table(("시드", "조건", "장르", *headers, "평가곡", "곡 비율", "아티스트"),
                   ((row.seed, row.condition, row.genre, *_listens_row(row), f"{row.tracks:,}",
                     f"{row.track_fraction:.2%}", f"{row.artists:,}") for row in rows.itertuples(index=False))),
            '</details>',
        ])
    sections.extend([
        '<p><a href="listens-metrics.csv">평가 지표 CSV</a> · <a href="listens-metrics-by-genre.csv">장르별 지표 CSV</a> · '
        '<a href="listens-factorial-effects.csv">방법별 효과 CSV</a> · '
        '<a href="listens-factorial-pairs.csv">조건 쌍별 차이 CSV</a></p>',
        '</section>',
    ])
    return sections


def _interpretation(grades, regression, grade_metrics, count_metrics, manifest, cohorts):
    train = manifest.iloc[cohorts[False, False]["training"]]
    filtered = manifest.iloc[cohorts[True, False]["training"]]
    capped = len(cohorts[False, True]["training"])
    high = int(train.stanine_grade.eq(9).sum())
    lost_high = high - int(filtered.stanine_grade.eq(9).sum())
    median = manifest.groupby("split").listens.median()
    removed = len(train) - len(filtered)
    parts = ['<section id="interpretation"><h2>결과 해석</h2>']
    for seed, scores in grade_metrics.groupby("seed"):
        test = scores.query("split == 'test'").set_index("condition").genre_macro_mae
        val = scores.query("split == 'validation'").set_index("condition").genre_macro_mae
        reg = count_metrics.query("seed == @seed and split == 'test'").set_index("condition")
        tracks = regression.query("seed == @seed and condition == 1 and split == 'test'")
        hits = tracks.sort_values(["listens", "track_id"], ascending=[False, True]).head((len(tracks) + 9) // 10)
        error = (tracks.predicted_listens - tracks.listens).abs().sum()
        hit_error = (hits.predicted_listens - hits.listens).abs().sum()
        evaluated = grades.query("seed == @seed and split == 'test'")
        predicted_nines = evaluated.predicted_grade.eq(9).sum()
        true_nines = int(scores.query("condition == 1 and split == 'test'").iloc[0].grade9_tracks)
        contrast = (' 가중 샘플링의 단독 개선 효과는 세 방법을 결합했을 때 유지되지 않았다.'
                    if test[3] < test[1] < test[8] else '')
        parts.extend([
            f'<h3>장르 균형과 인기곡 예측 · 시드 {int(seed)}</h3>',
            f'<p>테스트의 장르 평균 등급 오차는 기준선 <strong>{test[1]:.3f}등급</strong>, '
            f'가중 샘플링 단독 <strong>{test[3]:.3f}등급</strong>, 세 방법 동시 적용 '
            f'<strong>{test[8]:.3f}등급</strong>이었다. 값이 작을수록 정확하다.{contrast}</p>',
            f'<p>테스트에서 실제 재생 수 상위 10%인 {len(hits):,}곡은 평균 <strong>{hits.listens.mean():,.0f}회</strong> '
            f'재생됐고, 회귀 기준선은 평균 <strong>{hits.predicted_listens.mean():,.0f}회</strong>로 예측했다. '
            f'이 곡들이 전체 절대오차에서 차지한 비중은 {_number(hit_error / error if error else None, ".1%")}였다. '
            f'등급 과제에서는 실제 9등급이 {true_nines:,}곡이었고, 8개 조건을 통틀어 9등급으로 예측한 건수는 '
            f'{predicted_nines:,}건이었다. 장르별 평균 오차와 인기곡을 찾아내는 능력은 따로 볼 필요가 있다.</p>',
            '<details><summary>로그 오차의 변화가 재생 횟수로는 얼마나 큰가?</summary>',
            f'<p>기준선과 이상치 제거 + 상한 조건의 RMSE-log는 각각 {reg.loc[1,"rmse_log"]:.3f}, '
            f'{reg.loc[6,"rmse_log"]:.3f}였다. 곡당 평균 절대오차는 각각 {reg.loc[1,"mae_listens"]:,.1f}회와 '
            f'{reg.loc[6,"mae_listens"]:,.1f}회였다. 로그 척도에서는 1,000회를 500회로 예측한 경우와 '
            '10,000회를 5,000회로 예측한 경우의 오차가 거의 같다. 실제 차이는 500회와 5,000회다.</p></details>',
            '<details><summary>검증에서 본 효과가 테스트에서도 나타났나?</summary>',
            f'<p>세 방법을 함께 켰을 때 기준선 대비 장르 평균 등급 오차는 검증에서 {val[1]:.3f} → {val[8]:.3f}, '
            f'테스트에서 {test[1]:.3f} → {test[8]:.3f}였다. 실제 재생 수 중앙값은 학습 {median["training"]:,.1f}회, '
            f'검증 {median["validation"]:,.1f}회, 테스트 {median["test"]:,.1f}회였다. '
            '고정 Medium 테스트의 인기 분포가 검증과 다르므로 검증에서의 개선 폭을 그대로 기대하기 어렵다.</p></details>',
        ])
    parts.extend([
        '<details><summary>학습에서 어떤 곡이 빠졌나?</summary>',
        f'<p>이상치 제거로 전체 학습 {len(train):,}곡 중 {removed:,}곡({removed / len(train):.1%})이 빠졌다. '
        f'학습 9등급에서는 {high:,}곡 중 {lost_high:,}곡({_number(lost_high / high if high else None, ".1%")})이 빠졌다. '
        f'장르 상한만 적용하면 고유 학습곡은 {len(train):,}곡에서 {capped:,}곡으로 줄어든다. '
        'epoch당 추출 횟수가 같으므로 남은 곡을 더 자주 보게 된다. 인기곡 사례와 곡의 다양성이 줄어든 점은 '
        '복합 조건의 성능을 설명할 수 있는 가설이다.</p></details>',
        f'<p>이 비교는 {grade_metrics.seed.nunique()}개 학습 시드에서 얻은 결과다. 표본 제거와 분포 차이가 각각 얼마만큼 작용했는지는 확정하기 어렵다. '
        '인기곡 예측이 목적이라면 상위 10% 곡의 예측 평균과 실제 9등급 재현율을 함께 확인할 필요가 있다.</p></section>',
    ])
    return "\n".join(parts)


def _report_html(dataset_name, grade_tables, listens_tables, interpretation=""):
    sections = [
        '<!doctype html><html lang="ko"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>FMA 장르 불균형 실험 결과</title>',
        '<style>body{max-width:78rem;margin:2.5rem auto;padding:0 1rem;font:16px/1.6 system-ui,sans-serif;'
        'color:#182337;background:#f8fafc}h1,h2{line-height:1.25}a{color:#164b86}summary{cursor:pointer;'
        'font-weight:600}details{margin:1rem 0}table{width:100%;border-collapse:collapse;background:white;'
        'font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:.45rem .65rem;border-bottom:1px '
        'solid #dbe4ed;text-align:left}th{background:#e8eff7}.table-wrap{overflow-x:auto}</style></head><body><main>',
        '<h1>FMA 장르 불균형 실험 결과</h1>',
        f'<p>데이터셋은 <code>{escape(dataset_name)}</code>이다. 입력은 30초 음원의 128밴드 log-Mel, '
        'T148 음향 통계, 대표 장르다. 기존 재분할 manifest에서 아티스트·앨범 그룹으로 배정한 학습·검증과 '
        '고정 Medium 테스트를 유지한다.</p>',
        '<p>이상치 제거, 장르별 곡 수 상한, 장르 가중 샘플링은 학습에만 적용했다. 모든 조건과 시드는 '
        '원본 검증·테스트 분할의 전체 곡을 평가한다. 장르별 곡 비율은 해당 평가 분할의 전체 곡을 분모로 '
        '계산했다. 아티스트 수는 ID가 확인된 아티스트 기준이다.</p>',
    ]
    if listens_tables is not None:
        analysis_link = '<a href="#interpretation">결과 해석</a> · ' if interpretation else ''
        sections.append(f'<nav>{analysis_link}<a href="#stanine">스테나인 등급</a> · <a href="#listens">누적 재생 수</a></nav>')
    if interpretation:
        sections.append(interpretation)
    sections.extend(_grade_sections(*grade_tables))
    if listens_tables is not None:
        sections.extend(_listens_sections(*listens_tables))
    sections.append('</main></body></html>\n')
    return "\n".join(sections)


def write_comparison(predictions, output, *, dataset_name="fma-medium-large-resplit-v2", regression_predictions=None,
                     manifest=None, cohorts=None):
    """Publish full-split metrics and paired test effects for every seed and task."""
    split_references = {} if regression_predictions is not None else None
    splits = _validated_splits(predictions, split_references=split_references)
    metrics, genres = _metric_tables(splits, _grade_metrics, genre_mae=True)
    effects, pairs = _effect_tables(metrics, "genre_macro_mae", "mae_improvement")
    grade_tables = (metrics, genres, effects, pairs)
    names = ("metrics.csv", "metrics-by-genre.csv", "factorial-effects.csv", "factorial-pairs.csv")
    tables = dict(zip(names, grade_tables))
    listens_tables = None
    interpretation = ""
    if regression_predictions is not None:
        splits = _validated_splits(regression_predictions, regression=True, split_references=split_references)
        metrics, genres = _metric_tables(splits, _listens_metrics)
        if set(metrics.seed) != set(predictions.seed):
            raise ValueError("Stanine and listens predictions must contain the same seeds")
        effects, pairs = _effect_tables(metrics, "rmse_log", "rmse_log_improvement")
        listens_tables = (metrics, genres, effects, pairs)
        if manifest is not None and cohorts is not None:
            interpretation = _interpretation(predictions, regression_predictions, grade_tables[0], metrics, manifest, cohorts)
        tables.update((f"listens-{name}", frame) for name, frame in zip(names, listens_tables))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = "comparison.html"
    with TemporaryDirectory(prefix=".comparison-", dir=output) as staging:
        staged = Path(staging)
        for name, frame in tables.items():
            frame.to_csv(staged / name, index=False)
        (staged / report).write_text(_report_html(dataset_name, grade_tables, listens_tables, interpretation), encoding="utf-8")
        for name in (*tables, report):
            (staged / name).replace(output / name)
    return output / report
