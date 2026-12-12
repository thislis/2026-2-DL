"""Portable, non-executable analysis reports with raw numeric arrays."""

import base64
import csv
import html
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from music_popularity.artifacts import new_directory
from ..advice import build_advice, render_advice_lines
from .bundle import json_value


def _encode_json(value):
    return (json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _figure(method, result):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    values = np.asarray(result.get("values", []))
    if not values.size:
        return None
    figure = Figure(figsize=(10, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    if values.ndim == 1:
        names = result.get("feature_names", result.get("group_names", [str(i) for i in range(len(values))]))
        order = np.argsort(np.abs(values))[-20:]
        ax.barh(np.arange(len(order)), values[order], color=np.where(values[order] >= 0, "#b9363c", "#315ea8"))
        ax.set_yticks(np.arange(len(order)), [names[i] for i in order], fontsize=7)
        ax.axvline(0, color="#555", linewidth=.7)
        ax.set_xlabel("Contribution to expected grade" if result.get("unit") == "expected_grade"
                      else "Contribution to predicted log1p(listens)")
    elif values.ndim == 2:
        if method == "ig":
            bound = max(float(np.max(np.abs(values))), 1e-12)
            artist = ax.imshow(values, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound)
        else:
            artist = ax.imshow(values, origin="lower", aspect="auto", cmap="magma", vmin=0)
        ax.set_xlabel("Clip frame (see arrays for numeric attribution)")
        ax.set_ylabel("Mel bin")
        figure.colorbar(artist, ax=ax)
    else:
        return None
    ax.set_title(method)
    out = io.BytesIO()
    figure.savefig(out, format="png", dpi=120)
    return out.getvalue()


def export_report(prediction, explanations=None, output=None, *, comparison=None):
    """Return a ZIP; optionally atomically publish its files to a new directory."""
    explanations = explanations or {"methods": {}}
    files = {"prediction.json": _encode_json(prediction)}
    sections = []
    if comparison is not None:
        files["edits/comparison.json"] = _encode_json(comparison)
        if comparison.get("schema") == "genre-transfer/1":
            scores = comparison["scores"]
            field = scores["output"]
            heading = "기대 등급" if field == "expected_grade" else "로그 재생 수"
            table = [f"<h2>장르 변환 · {heading}</h2><p>음량 보정 후의 모델 반응입니다.</p>",
                     "<table><tr><th>장르 설정</th><th>원곡</th><th>변환곡</th><th>차이</th></tr>"]
            for item in scores["rows"]:
                a, c = item["original"][field], item["converted"][field]
                genre = "모름" if item["genre"] == "unknown" else html.escape(item["genre"])
                table.append(f"<tr><td>{genre}</td><td>{a:.4f}</td><td>{c:.4f}</td><td>{c - a:+.4f}</td></tr>")
            sections.append("".join(table) + "</table>")
            sections.append("<details><summary>장르 변환 기록</summary><pre>" +
                            html.escape(files["edits/comparison.json"].decode()) + "</pre></details>")
        else:
            sections.append("<h2>편집 전후 비교</h2><pre>" +
                            html.escape(files["edits/comparison.json"].decode()) + "</pre>")
    advice = None
    if prediction.get("target") != "stanine_grade":
        advice = build_advice(explanations)
    if advice:
        files["advice/advice.json"] = _encode_json(advice)
        items = "".join(f"<li>{html.escape(line)}</li>" for line in render_advice_lines(advice))
        sections.append(f"<h2>예시 조언 (음악가 관점)</h2><p>기존 SHAP 설명에 연결한 예시 문구입니다.</p><ul>{items}</ul>")
    compact = {key: value for key, value in explanations.items() if key != "methods"}
    compact["methods"] = {}
    arrays = {}
    rows = []
    for method, result in explanations.get("methods", {}).items():
        metadata = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                array_name = f"{method}_{key}"
                arrays[array_name] = value
                metadata[key] = {"array": array_name, "shape": list(value.shape)}
            else:
                metadata[key] = value
        compact["methods"][method] = metadata
        sections.append(f"<h2>{html.escape(method)}</h2><pre>{html.escape(_encode_json(metadata).decode())}</pre>")
        if result.get("status") != "completed":
            continue
        values = np.asarray(result.get("values", []))
        if values.ndim == 1:
            names = result.get("feature_names", result.get("group_names", [str(i) for i in range(len(values))]))
            rows.extend((method, name, float(value)) for name, value in zip(names, values))
        image = _figure(method, result)
        if image:
            files[f"figures/{method}.png"] = image
            encoded = base64.b64encode(image).decode("ascii")
            sections.append(f'<img alt="{html.escape(method)}" src="data:image/png;base64,{encoded}">')
    if arrays:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        files["explanations/arrays.npz"] = buffer.getvalue()
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    ordinal = prediction.get("target") == "stanine_grade"
    writer.writerow(["method", "feature", "contribution_expected_grade" if ordinal else "contribution_log_listens"])
    writer.writerows(rows)
    files["explanations/feature-contributions.csv"] = table.getvalue().encode("utf-8-sig")
    files["explanations/manifest.json"] = _encode_json(compact)
    description = ("FMA 카탈로그 기준 예상 인기 등급을 표시합니다. 설명의 기준 출력은 기대 등급입니다. "
                   "음원 설명은 정형 입력을 고정하며 음향 통계 설명은 오디오를 고정합니다."
                   if ordinal else
                   "수집 시점의 관측 청취 카운터에 대한 모델 예측입니다. 실제 음악 수정의 인과 효과가 아닙니다. "
                   "조건부 SHAP과 오디오 IG를 합쳐 전체 예측 분해로 해석하지 않습니다.")
    document = ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>FMA 분석 보고서</title>'
                '<style>body{max-width:1100px;margin:35px auto;font:16px/1.6 sans-serif;padding:0 20px}'
                'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:16px}'
                'img{max-width:100%}</style><h1>FMA 음악 예측·설명</h1>'
                f'<p>{description}</p>'
                '<h2>예측·입력 기록</h2><pre>' + html.escape(_encode_json(prediction).decode()) + '</pre>'
                + ''.join(sections) + '</html>')
    files["report.html"] = document.encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in files.items():
            target.writestr(name, data)
    zipped = archive.getvalue()
    if output is not None:
        with new_directory(Path(output)) as out:
            for name, data in files.items():
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (out / "report.zip").write_bytes(zipped)
    return zipped
