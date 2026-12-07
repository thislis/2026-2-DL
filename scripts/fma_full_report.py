"""Summarize the completed full-cohort evaluation, including the T518 comparator."""
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.fma.common import load_json, write_json
from music_popularity.fma.evaluation import paired_artist_bootstrap


ROOT = Path('runs/fma-full-v1')
T518 = Path('runs/fma-t518-official-v1')
DOCS = Path('docs/next-version')
SEEDS = (42, 2026, 3407)
MODELS = {
    'mean': '학습 평균', 'genre-mean': '축소 장르 평균', 'rf': 'RF · T148+장르',
    'lightgbm': 'LightGBM · T148+장르', 'ft': 'FT · T148+장르', 'cnn': 'CNN · Mel+장르',
    'blend': 'FT·CNN 예측 가중 평균', 'fusion': '결합 · Mel+T148+장르',
    'ft-no-genre': 'FT · T148', 'cnn-no-genre': 'CNN · Mel', 't518': 'LightGBM · T518+장르',
}


def directory(family, seed, split):
    if family == 't518':
        return (T518 / 'test' if split == 'test' else T518) / f's{seed}'
    return Path('runs') / f'fma-full-v1-{family}-s{seed}'


def main():
    scores, by_genre = [], []
    cohort = pd.read_parquet('data/processed/fma-medium-v1/manifest.parquet')
    test_ids = np.sort(cohort.loc[cohort.split.eq('test'), 'track_id'].to_numpy())
    aligned = {}
    for family in MODELS:
        for seed in SEEDS:
            val = load_json(directory(family, seed, 'validation') / 'metrics-validation.json')
            result = directory(family, seed, 'test')
            test = load_json(result / 'metrics-test.json')
            scores.append(dict(family=family, seed=seed, validation_rmse_log=val['rmse_log'],
                               **{key: test[key] for key in ('rmse_log', 'mae_log', 'r2_log', 'spearman', 'mae_count')}))
            by_genre.append(pd.read_csv(result / 'metrics-by-genre-test.csv').assign(family=family, seed=seed))
            prediction = pd.read_csv(result / 'predictions-test.csv').sort_values('track_id')
            if not np.array_equal(prediction.track_id.to_numpy(), test_ids):
                raise ValueError(f'Test track IDs differ: {family}, seed {seed}')
            if family in ('lightgbm', 't518'):
                aligned[family, seed] = prediction
    frame = pd.DataFrame(scores)
    frame.to_csv(ROOT / 'all-model-scores.csv', index=False)
    pd.concat(by_genre, ignore_index=True).to_csv(ROOT / 'all-model-genre-scores.csv', index=False)
    reference = aligned['lightgbm', SEEDS[0]]
    for series in aligned.values():
        if not np.allclose(series.actual_log_listens, reference.actual_log_listens, rtol=0, atol=1e-6):
            raise ValueError('Different targets in paired comparison')
    interval = paired_artist_bootstrap(reference.actual_log_listens,
                                       [aligned['t518', seed].predicted_log_listens for seed in SEEDS],
                                       [aligned['lightgbm', seed].predicted_log_listens for seed in SEEDS],
                                       reference.artist_group, repeats=1000, seed=42)
    write_json(ROOT / 't518-minus-t148-lightgbm.json', interval)
    means = frame.groupby('family').mean(numeric_only=True)
    stds = frame.groupby('family').rmse_log.std()
    lines = ['# FMA Medium 전체 모델 실험 결과', '',
             '공식 분할에 따라 18,002곡으로 학습하고 2,189곡으로 설정을 선택했다. 아래는 동일한 test 2,242곡에서 seed 42, 2026, 3407로 측정한 평균이다. ± 값은 seed 간 표본 표준편차다.', '',
             '| 모델과 입력 | validation RMSE-log | test RMSE-log ± SD | MAE-log | R²-log | Spearman | MAE (청취 수) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for model, label in MODELS.items():
        row = means.loc[model]
        rho = f'{row.spearman:.4f}' if np.isfinite(row.spearman) else '정의되지 않음'
        lines.append(f'| {label} | {row.validation_rmse_log:.4f} | {row.rmse_log:.4f} ± {stds[model]:.4f} | {row.mae_log:.4f} | {row.r2_log:.4f} | {rho} | {row.mae_count:,.1f} |')
    lo, hi = interval['ci95']
    pairs = load_json(ROOT / 'test/paired-artist-bootstrap.json')
    lines += ['', '## 결합 모델과 장르 입력의 효과', '',
              '음수는 앞 모델의 test RMSE-log가 더 작다는 뜻이다. 95% 구간은 같은 곡의 예측을 짝지어 아티스트 단위로 1,000회 재표집해 계산했다.', '',
              '| 앞 모델 | 뒤 모델 | RMSE-log 차이 | 95% 구간 |', '|---|---|---:|---:|']
    for a, b in [('fusion', 'ft'), ('fusion', 'cnn'), ('fusion', 'blend'), ('ft', 'ft-no-genre'), ('cnn', 'cnn-no-genre')]:
        pair = next(x for x in pairs if {x['model_a'], x['model_b']} == {a, b})
        sign = 1 if pair['model_a'] == a else -1
        left, right = sorted(sign * endpoint for endpoint in pair['ci95'])
        lines.append(f'| {MODELS[a]} | {MODELS[b]} | {sign * pair["mean_seed_rmse_difference"]:.4f} | [{left:.4f}, {right:.4f}] |')
    lines += ['', f'동일 아티스트 단위로 1,000회 재표집한 T518 LightGBM과 T148 LightGBM의 test RMSE-log 차이(T518 − T148)는 {interval["mean_seed_rmse_difference"]:.4f}, 95% 구간은 [{lo:.4f}, {hi:.4f}]이다.', '',
              'seed별 전체·장르별 지표는 `runs/fma-full-v1/all-model-scores.csv`와 `all-model-genre-scores.csv`에 있다. 곡별 예측과 학습 이력은 각 run에서 확인할 수 있다.', '',
              '[모델 설정 및 실험 절차](fma-full-model-protocol.md) · [설명 분석](fma-explanation-results.md) · [T518 기준 모델](fma-t518-results.md)', '']
    (DOCS / 'fma-full-model-results.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
