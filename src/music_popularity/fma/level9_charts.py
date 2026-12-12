"""Offline charts for the level9 study's fixed test set."""

import json


REPORT_STYLE = """
:root{color-scheme:light;--ink:#152d31;--muted:#4b6569;--line:#d8e4e4;
  --paper:#f2f7f7;--card:#fff;--use:#086a66;--omit:#5265a1;--rise:#9f4531}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Malgun Gothic",sans-serif}
main{max-width:80rem;margin:auto;padding:clamp(.85rem,3vw,2rem)}
header{padding:clamp(1.2rem,4vw,2.8rem);background:#143538;color:#fff;border-radius:1rem}
header h1{max-width:34ch;margin:0;font-size:clamp(1.45rem,3.3vw,2.42rem);line-height:1.3;text-wrap:balance}
header h1,header p,.chart-label{word-break:keep-all;overflow-wrap:anywhere}
header p{max-width:76ch;margin:.8rem 0 0;color:#e6efef}
a{color:var(--use);text-underline-offset:.16em}
header a{color:#b7ebe3}
h2{margin:1.65rem 0 .65rem;font-size:1.25rem}
h3{margin:0;font-size:1.08rem}
details{margin:1rem 0}
summary{cursor:pointer;font-weight:650}
#result-tables{background:var(--card);border:1px solid var(--line);border-radius:.85rem;padding:1rem}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:.4rem .7rem;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:var(--paper)}
.chart-controls,.chart-key{display:flex;flex-wrap:wrap;align-items:end;gap:.65rem 1rem;margin:.6rem 0 1rem}
.chart-controls label,.grade-control{display:grid;gap:.25rem;color:var(--muted);font-size:.86rem;font-weight:650}
.chart-controls select,.grade-control select{font:inherit;min-height:2.6rem;padding:.35rem 1.6rem .35rem .55rem;
  border:1px solid #aec3c3;border-radius:.45rem;background:var(--card);color:var(--ink);max-width:100%}
.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;align-items:stretch}
.chart-card{margin:0;min-width:0;padding:clamp(.8rem,2.1vw,1.35rem);border:1px solid var(--line);
  border-radius:.85rem;background:var(--card)}
.chart-card p{color:var(--muted);font-size:.84rem;margin:.3rem 0 .85rem}
.chart-key{align-items:center;color:var(--muted);font-size:.84rem;margin-bottom:.65rem}
.chart-key span::before{content:"";display:inline-block;width:.75em;height:.75em;margin-right:.35em;
  border-radius:.16em;background:var(--series)}
.use{--series:var(--use)}
.omit{--series:var(--omit)}
.rise{--series:var(--rise)}
.chart-rows{display:grid;grid-template-columns:minmax(0,9rem) minmax(0,1fr) minmax(4.1ch,auto);
  gap:.55rem .55rem;align-items:center;margin-top:.9rem}
.chart-label{font-size:.85rem;line-height:1.25}
.chart-label small{display:block;color:var(--muted);margin-top:.12rem;font-size:.75rem}
.chart-value{text-align:right;font-size:.83rem;font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}
.chart-track{position:relative;height:.8rem;background:var(--paper);border-radius:.15rem}
.chart-mark{position:absolute;inset-block:0;left:var(--start,0%);width:var(--width);
  background:var(--series);border-radius:.15rem}
.chart-zero{position:absolute;left:50%;height:100%;border-left:1px solid #819a9d}
.chart-axis{grid-column:2;display:grid;grid-template-columns:repeat(3,1fr);color:var(--muted);
  font-size:.73rem;font-variant-numeric:tabular-nums}
.chart-axis span:nth-child(2){text-align:center}
.chart-axis span:last-child{text-align:right}
.grade-heading{display:flex;align-items:start;justify-content:space-between;gap:.55rem;flex-wrap:wrap}
.grade-plot{display:grid;grid-template-columns:auto minmax(0,1fr);gap:.35rem .5rem;margin:1rem 0 0}
.grade-axis{display:flex;height:9rem;flex-direction:column;justify-content:space-between;
  align-items:end;color:var(--muted);font-size:.73rem;font-variant-numeric:tabular-nums;line-height:1}
.grade-columns,.grade-labels{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:.2rem}
.grade-columns{height:9rem;align-items:stretch;border-bottom:1px solid #819a9d;border-top:1px solid var(--line);
  background:linear-gradient(to bottom,transparent calc(50% - .5px),var(--line) 50%,transparent calc(50% + .5px))}
.grade-group{display:flex;align-items:end;justify-content:center;gap:.15rem}
.grade-bar{width:min(36%,1.45rem);height:var(--height);background:var(--series);border-radius:.15rem .15rem 0 0}
.grade-labels{grid-column:2;text-align:center;color:var(--muted);font-size:.79rem}
.grade-labels span:last-child{color:var(--ink);font-weight:750}
.grade-readout{margin:.6rem 0 0!important;font-variant-numeric:tabular-nums}
@media(max-width:52rem){.chart-grid{grid-template-columns:1fr}}
@media(max-width:25rem){.chart-rows{grid-template-columns:minmax(0,6.3rem) minmax(0,1fr) minmax(4.1ch,auto)}}
"""

CHART_MARKUP = """
<section id="test-charts" aria-labelledby="chart-heading">
<h2 id="chart-heading">테스트 성능과 학습 비용</h2>
<div class="chart-controls">
  <label>예측 과제<select id="chart-task">
    <option value="stanine">인기 등급</option><option value="listens">누적 재생 수</option>
  </select></label>
  <label>테스트 범위<select id="chart-scope"></select></label>
  <label>오차 지표<select id="chart-metric"></select></label>
</div>
<div class="chart-key">
  <span class="use">Experimental 학습에 사용</span><span class="omit">Experimental 학습에 미사용</span>
</div>
<div class="chart-grid">
  <figure class="chart-card">
    <figcaption><h3>조건별 오차</h3><p id="score-caption" aria-live="polite"></p></figcaption>
    <div id="score-chart"></div>
  </figure>
  <figure class="chart-card">
    <figcaption><h3>Experimental 제외 효과</h3>
      <p>미사용 오차 − 사용 오차. 음수는 오차 감소, 양수는 증가를 뜻합니다.</p>
    </figcaption>
    <div id="effect-chart"></div>
  </figure>
  <figure class="chart-card">
    <figcaption class="grade-heading">
      <div><h3>실제 등급별 오차</h3><p id="grade-caption"></p></div>
      <label class="grade-control">학습곡 처리<select id="chart-treatment"></select></label>
    </figcaption>
    <div id="grade-chart"></div>
    <p class="grade-readout" id="grade-readout" aria-live="polite"></p>
  </figure>
  <figure class="chart-card">
    <figcaption><h3>조건별 학습 시간</h3><p id="cost-caption"></p></figcaption>
    <div id="cost-chart"></div>
  </figure>
</div>
<noscript><p>그래프를 사용하려면 JavaScript를 켜세요. 아래 결과표에서도 수치를 확인할 수 있습니다.</p></noscript>
</section>
"""

CHART_SCRIPT = """
(() => {
  const data = JSON.parse(document.getElementById("level9-chart-data").textContent);
  const root = document.getElementById("test-charts");
  const byId = name => root.querySelector("#" + name);
  const task = byId("chart-task");
  const scope = byId("chart-scope");
  const metric = byId("chart-metric");
  const treatment = byId("chart-treatment");
  const conditions = data.conditions;
  const series = condition => conditions[condition].experimental ? "use" : "omit";
  const shortName = condition => conditions[condition].experimental ? "사용" : "미사용";
  const format = (value, decimals = 0) => value.toLocaleString("ko-KR", {
    minimumFractionDigits: decimals, maximumFractionDigits: decimals
  });
  const signed = (value, decimals) => (value < 0 ? "−" : value > 0 ? "+" : "") + format(Math.abs(value), decimals);
  const limit = maximum => {
    if (!(maximum > 0)) return 1;
    const magnitude = 10 ** Math.floor(Math.log10(maximum));
    return ([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(step => maximum <= step * magnitude)) * magnitude;
  };
  const setOptions = (select, entries) => select.replaceChildren(
    ...entries.map(([value, label]) => new Option(label, value))
  );
  const precision = key => key === "mae_listens" ? 0 : 3;
  const unit = key => key === "mae_listens" ? "회" : key === "rmse_log" ? "로그 단위" : "등급";
  const tooltip = label => ' title="' + label + '"';
  const templates = Object.values(conditions).map(condition => condition.treatment);
  setOptions(scope, Object.entries(data.scopes));
  setOptions(treatment, [...new Set(templates)].map(name => [name, name]));

  function renderRows(target, rows, formatValue, {signedScale = false, axis = formatValue} = {}) {
    if (!rows.length) {
      target.textContent = "이 범위에서 비교할 수 있는 값이 없습니다.";
      return;
    }
    const max = limit(Math.max(...rows.map(row => Math.abs(row.value))));
    const scale = signedScale ? max * 2 : max;
    const start = row => signedScale ? 50 + Math.min(0, row.value) / scale * 100 : 0;
    const axisLabels = signedScale ? [-max, 0, max] : [0, max / 2, max];
    const marks = rows.map(row => {
      const value = formatValue(row.value);
      const name = row.label + (row.detail ? " · " + row.detail : "");
      const label = '<div class="chart-label">' + row.label +
        (row.detail ? '<small>' + row.detail + '</small>' : '') + '</div>';
      return label + '<div class="chart-track"' + tooltip(name + " " + value) + '>' +
        (signedScale ? '<span class="chart-zero"></span>' : '') +
        '<span class="chart-mark ' + row.color + '" style="--start:' + start(row) +
        '%;--width:' + (Math.abs(row.value) / scale * 100) + '%"></span></div>' +
        '<div class="chart-value">' + value + '</div>';
    });
    target.innerHTML = '<div class="chart-rows">' + marks.join("") + '<div class="chart-axis" aria-hidden="true">' +
      axisLabels.map(value => '<span>' + axis(value) + '</span>').join("") + '</div></div>';
  }

  function renderScores() {
    const key = metric.value;
    const all = data.results[task.value].filter(row => row.scope === scope.value);
    const rows = all.filter(row => Number.isFinite(row[key])).map(row => ({
      label: row.condition + ". " + conditions[row.condition].treatment,
      detail: shortName(row.condition), color: series(row.condition), value: row[key]
    }));
    const valueLabel = value => format(value, precision(key));
    const caption = data.labels[key] + " · 낮을수록 좋음";
    byId("score-caption").textContent = all.length ? caption + " · " + format(all[0].tracks) + "곡" : caption;
    renderRows(byId("score-chart"), rows, valueLabel);

    const pairs = data.pairs.filter(row => row.task === task.value && row.scope === scope.value &&
      row.metric === key && Number.isFinite(row.difference)).map(row => ({
      label: conditions[row.reference_condition].treatment,
      detail: row.reference_condition + " → " + row.changed_condition,
      color: row.difference > 0 ? "rise" : "use", value: row.difference
    }));
    const delta = value => signed(value, precision(key));
    renderRows(byId("effect-chart"), pairs, delta, {signedScale: true});
  }

  function renderGrades() {
    const key = data.metrics[task.value][1];
    const rows = data.grades[task.value].filter(row => conditions[row.condition].treatment === treatment.value);
    const max = limit(Math.max(...rows.filter(row => Number.isFinite(row[key])).map(row => row[key])));
    const formatter = value => format(value, key === "mae_listens" ? 0 : 2);
    byId("grade-caption").textContent = "전체 테스트를 실제 등급 1–9로 나눠 비교 · " + data.labels[key];
    const groups = Array.from({length: 9}, (_, index) => {
      const grade = index + 1;
      const gradeRows = rows.filter(row => row.actual_grade === grade);
      const bars = gradeRows.filter(row => Number.isFinite(row[key])).map(row => {
        const label = grade + "등급 · " + shortName(row.condition) + " · " + formatter(row[key]) +
          " " + unit(key) + " · " + format(row.tracks) + "곡";
        return '<span class="grade-bar ' + series(row.condition) + '" style="--height:' +
          (row[key] / max * 100) + '%"' + tooltip(label) + '></span>';
      });
      return '<div class="grade-group">' + bars.join("") + '</div>';
    });
    const last = rows.filter(row => row.actual_grade === 9 && Number.isFinite(row[key]));
    const lastGrade = last.map(row => shortName(row.condition) + " " + formatter(row[key]) + " " + unit(key));
    const summary = "실제 9등급 " + (last.length ? format(last[0].tracks) + "곡 · " + lastGrade.join(" / ") : "곡 없음");
    const axis = [max, max / 2, 0].map(value => '<span>' + formatter(value) + '</span>');
    byId("grade-chart").innerHTML = '<div class="grade-plot" role="img" aria-label="실제 등급별 ' +
      data.labels[key] + '. ' + summary + '">' +
      '<div class="grade-axis" aria-hidden="true">' + axis.join("") + '</div>' +
      '<div class="grade-columns">' + groups.join("") + '</div>' +
      '<div class="grade-labels" aria-hidden="true">' +
      Array.from({length: 9}, (_, index) => '<span>' + (index + 1) + '</span>').join("") + '</div></div>';
    byId("grade-readout").textContent = summary;
  }

  function renderCosts() {
    const rows = data.costs.filter(row => row.task === task.value).map(row => ({
      label: row.condition + ". " + conditions[row.condition].treatment, color: series(row.condition),
      detail: shortName(row.condition) + " · 선택 " + row.selected_epoch + " / 종료 " + row.stop_epoch,
      value: row.elapsed_seconds / 60
    }));
    byId("cost-caption").textContent = data.tasks[task.value] + " · 학습 시간(분)과 선택·종료 epoch";
    renderRows(byId("cost-chart"), rows, value => format(value, 1) + "분", {axis: value => format(value)});
  }

  function changeTask() {
    setOptions(metric, data.metrics[task.value].map(key => [key, data.labels[key]]));
    renderScores();
    renderGrades();
    renderCosts();
  }
  task.addEventListener("change", changeTask);
  for (const select of [scope, metric]) select.addEventListener("change", renderScores);
  treatment.addEventListener("change", renderGrades);
  changeTask();
})();
"""


def render_charts(tables, task_names, scopes, metrics, labels, conditions):
    def records(name, columns):
        return json.loads(tables[name][columns].to_json(orient="records", double_precision=15))

    pairs = tables["comparisons"]
    experimental_only = pairs.changed_condition.eq(pairs.reference_condition + 1)
    experimental_only &= pairs.reference_condition.isin(
        number for number, condition in conditions.items() if condition["experimental"]
    )
    data = {
        "tasks": task_names, "scopes": scopes, "metrics": metrics, "labels": labels, "conditions": conditions,
        "results": {task: records(f"{task}-metrics", ["condition", "scope", "tracks", *metrics[task]])
                    for task in task_names},
        "grades": {task: records(f"{task}-by-grade", ["condition", "actual_grade", "tracks", metrics[task][1]])
                   for task in task_names},
        "costs": records("training-costs", ["task", "condition", "selected_epoch", "stop_epoch", "elapsed_seconds"]),
        "pairs": json.loads(pairs.loc[experimental_only, ["task", "scope", "metric", "reference_condition",
                                                         "changed_condition", "difference"]]
                            .to_json(orient="records", double_precision=15)),
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (f'{CHART_MARKUP}<script id="level9-chart-data" type="application/json">{payload}</script>'
            f"<script>{CHART_SCRIPT}</script>")
