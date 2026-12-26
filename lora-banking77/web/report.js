function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
const pct = (n) => (n * 100).toFixed(2) + "%";
function table(headers, rows) {
  const el = node("table");
  const head = el.createTHead().insertRow();
  for (const h of headers) head.append(node("th", h));
  const body = el.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((val) => (tr.insertCell().textContent = val));
  }
  const wrap = node("div", undefined, "table-wrap");
  wrap.append(el);
  return wrap;
}
export async function renderReport(container) {
  const response = await fetch("/report");
  if (!response.ok) throw new Error();
  const { results, validation } = await response.json();
  const test = results.final_test.lora_qwen3;
  const metrics = node("div", undefined, "metrics");
  for (const [title, value] of [
    ["Test accuracy", pct(test.accuracy)],
    ["Macro F1", test.macro_f1.toFixed(4)],
    ["Valid labels", pct(test.valid_label_rate)],
  ]) {
    const item = node("div");
    item.append(node("span", title), node("strong", value));
    metrics.append(item);
  }
  const comparisons = node("section", undefined, "panel report-panel");
  const row = (name, m) => [
    name,
    m.split,
    pct(m.accuracy),
    m.macro_f1.toFixed(4),
    pct(m.valid_label_rate),
  ];
  comparisons.append(
    node("h2", "Model comparison"),
    table(
      ["Model", "Split", "Accuracy", "Macro F1", "Valid labels"],
      [
        row("Qwen3 + LoRA", test),
        row("Base Qwen3", results.final_test.base_qwen3_zeroshot),
        row("Qwen3 + LoRA", validation.metrics),
        row("TF-IDF + logistic regression", results.baselines_val.tfidf_logreg),
        row("Base Qwen3", results.baselines_val.base_qwen3_zeroshot),
      ],
    ),
    node(
      "p",
      "The base prompt omitted the names of the 77 labels. Its zero score reflects that exact prompt. Compare models on the same split and sample size.",
    ),
  );
  const errors = node("section", undefined, "panel report-panel");
  errors.append(
    node("h2", "Frequent validation errors"),
    table(
      ["Expected label", "Model output", "Count"],
      validation.confusions.slice(0, 5).map((c) => [c.expected, c.predicted, c.count]),
    ),
  );
  const detail = node("details", undefined, "panel report-panel");
  detail.append(
    node("summary", "All 77 intents · validation"),
    table(
      ["Intent", "Precision", "Recall", "F1", "Rows"],
      Object.entries(validation.by_intent).map(([id, m]) => [
        id,
        pct(m.precision),
        pct(m.recall),
        m["f1-score"].toFixed(3),
        m.support,
      ]),
    ),
  );
  container.replaceChildren(metrics, comparisons, errors, detail);
}
