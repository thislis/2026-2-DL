"""Run the full FMA experiment in order; retain logs and reuse completed outputs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


RUNS = Path('runs/fma-full-v1')
DATA = Path('data/processed/fma-medium-v1')
DOCS = Path('docs/next-version')
EXTRACTION = Path('runs/fma-full-extraction.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_text(path, content):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(content, encoding='utf-8')
    tmp.replace(path)


def status(stage, **details):
    value = dict(stage=stage, updated=datetime.now().astimezone().isoformat(), **details)
    atomic_text(RUNS / 'workflow-status.json', json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    print(value, flush=True)


def execute(stage, script, *args):
    log = RUNS / 'logs' / (stage + '.log')
    status(stage, log=str(log))
    with log.open('a', encoding='utf-8') as stream:
        command = [sys.executable, '-X', 'utf8', '-u', 'scripts/' + script, *args]
        print(f'\n{datetime.now().isoformat()} {command}', file=stream, flush=True)
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        status('failed', failed_stage=stage, returncode=result.returncode, log=str(log))
        raise SystemExit(result.returncode)


def publish():
    """Retire only the two completed list items and preserve unrelated edits."""
    model_result = read(RUNS / 'test/complete.json')
    xai_result = read(RUNS / 'xai/test/summary.json')
    if model_result['test_tracks'] != 2242 or model_result['runs'] != 30:
        raise RuntimeError('Incomplete model comparison')
    if xai_result['status'] != 'complete':
        raise RuntimeError('Review XAI result before retiring the experiment from the task list')
    for path in (DOCS / 'fma-full-model-results.md', DOCS / 'fma-explanation-results.md',
                 RUNS / 'all-model-scores.csv', Path('runs/fma-t518-official-v1/test/metrics-all-seeds.csv')):
        if not path.is_file():
            raise RuntimeError(f'Missing result: {path}')
    path = DOCS / 'implementation-status.md'
    before, divider, remaining = path.read_text(encoding='utf-8').partition('## 다음 실험과 남은 기능')
    if not divider:
        raise RuntimeError('Remaining tasks section missing')
    items = ('1. 확정한 22,433곡 전체의 T148·Mel을 추출하고 전체 training 통계를 fit한다. 동일 cohort의 주요 모델·장르 ablation을 튜닝하고 설정을 고정한 뒤 3 seeds와 test 비교를 실행한다.',
             '2. 공식 T518 LightGBM 보조 기준, seed/baseline/steps 설명 안정성의 일괄 집계, 최종 대표 사례 선택을 추가한다.')
    message = '전체 22,433곡의 특성 추출과 3개 seed 모델 비교, T518 기준 실험, 대표곡 설명 집계를 완료했다. [모델 비교 결과](fma-full-model-results.md) · [설명 분석 결과](fma-explanation-results.md)\n\n'
    if message not in before:
        if not all(item in remaining.splitlines() for item in items):
            raise RuntimeError('Task text changed during experiment; review before updating')
        for item in items:
            remaining = remaining.replace(item+'\n', '', 1)
        remaining = remaining.replace('\n3. GUI에 사전 계산된', '\n1. GUI에 사전 계산된', 1)
        before = before.replace('전체 정제 데이터 학습·튜닝·3 seeds·test 비교는 아직 수행하지 않았으며 특정 R²나 결합 모델의 우승을 주장하지 않는다.', '전체 데이터의 최종 성능은 별도 모델 비교 보고서에 기록했다.')
        atomic_text(path, before+message+divider+remaining)
    history = Path('docs/history.md')
    entry = 'FMA 전체 정제 데이터의 동일 test 곡으로 주요 모델·장르 제거 모델·T518 기준을 비교하고, 대표곡의 설명 안정성을 집계해 모델 및 설명 보고서에 기록했다.'
    history_text = history.read_text(encoding='utf-8')
    if entry not in history_text:
        atomic_text(history, history_text.rstrip()+f'\n\n- {datetime.now():%Y-%m-%d} — {entry}\n')


def run(wait_for_extract):
    marker = DATA / 'features-complete.json'
    if wait_for_extract and not marker.exists():
        status('awaiting-active-extraction')
        while not marker.exists():
            if EXTRACTION.exists() and read(EXTRACTION).get('status') == 'failed':
                raise RuntimeError('Active extraction failed; see runs/fma-full-extraction.json')
            time.sleep(15)
    if not marker.exists():
        execute('extract', 'fma_qa_pilot.py', 'extract', '--dataset', 'fma-medium-v1', '--workers', '4',
                '--output', str(RUNS / f'extract-{time.time_ns()}.json'))
    if read(marker)['rows'] != 22433:
        raise RuntimeError('Full feature count differs from audited cohort')
    if not Path('runs/fma-t518-official-v1/s3407/metrics-validation.json').is_file():
        execute('t518-fit', 'fma_t518.py', 'fit')
    for phase, completion in [('tune','frozen.json'),('train','final-runs.json')]:
        if not (RUNS / completion).is_file():
            execute(phase, 'fma_full_models.py', phase, '--device', 'cuda')
    validation = RUNS / 'xai/validation/summary.json'
    if not validation.is_file() or read(validation)['status'] != 'complete':
        execute('xai-validation', 'fma_full_xai.py', '--split', 'validation')
    if not (RUNS / 'test/complete.json').is_file():
        execute('test', 'fma_full_models.py', 'test', '--device', 'cuda')
    if not Path('runs/fma-t518-official-v1/test/metrics-all-seeds.csv').is_file():
        execute('t518-test', 'fma_t518.py', 'test')
    execute('xai-test', 'fma_full_xai.py', '--split', 'test')
    execute('report', 'fma_full_report.py')
    publish()
    status('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-active-extraction', action='store_true')
    args = parser.parse_args()
    (RUNS / 'logs').mkdir(parents=True, exist_ok=True)
    try:
        run(args.wait_for_active_extraction)
    except Exception as exc:
        previous = RUNS / 'workflow-status.json'
        status('failed', failed_stage=read(previous)['stage'] if previous.exists() else 'startup', error=str(exc))
        raise
