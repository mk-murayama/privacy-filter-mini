// Scores the rules on ../data/synth.json, the fictional business texts made for training the model.
// gen_data.py made those texts, and the rules were written with its formats in view, so for those
// formats the numbers are an upper bound, not an estimate for real documents.
import { readFileSync } from "node:fs";
import { LABELS, detect, mask, unmask } from "../src/index.js";

const rows = JSON.parse(readFileSync(new URL("../../data/synth.json", import.meta.url), "utf8"));
const stats = new Map();
let roundTripFailures = 0;

for (const row of rows) {
  const found = detect(row.text);
  for (const label of LABELS) {
    const gold = row.spans.filter((s) => s[2] === label);
    const pred = found.filter((s) => s.label === label);
    const overlaps = (p, g) => p.start < g[1] && g[0] < p.end;
    const key = row.lang + " " + label;
    const st = stats.get(key) ?? { gold: 0, pred: 0, goldHit: 0, goldExact: 0, predHit: 0 };
    st.gold += gold.length;
    st.pred += pred.length;
    st.goldHit += gold.filter((g) => pred.some((p) => overlaps(p, g))).length;
    st.goldExact += gold.filter((g) => pred.some((p) => p.start === g[0] && p.end === g[1])).length;
    st.predHit += pred.filter((p) => gold.some((g) => overlaps(p, g))).length;
    stats.set(key, st);
  }
  const masked = mask(row.text);
  if (unmask(masked.text, masked.entities) !== row.text) roundTripFailures++;
}

const ratio = (a, b) => (b === 0 ? "-" : (a / b).toFixed(3));
console.log("| 言語 | ラベル | 正解の数 | 拾えた割合（重なり） | 拾えた割合（完全一致） | 当たった割合（重なり） |");
console.log("|---|---|---|---|---|---|");
for (const [key, st] of [...stats].sort()) {
  if (st.gold === 0 && st.pred === 0) continue;
  const [lang, label] = key.split(" ");
  console.log(
    "| " + [lang, label, st.gold, ratio(st.goldHit, st.gold), ratio(st.goldExact, st.gold), ratio(st.predHit, st.pred)].join(" | ") + " |",
  );
}
console.log("\n" + rows.length + " texts, mask then unmask failed on " + roundTripFailures);
