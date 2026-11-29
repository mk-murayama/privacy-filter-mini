// transformers.js で小さくしたモデルを読み込み、日本語と英語の文で個人情報を拾えるか確かめる。
import { pipeline, env } from "@huggingface/transformers";

env.allowRemoteModels = false;
env.localModelPath = "/home/claude/pf-small/";
const device = process.argv[2] || "cpu";
const model = process.argv[3] || "jsmodel";

const t0 = Date.now();
const clf = await pipeline("token-classification", model, { dtype: "q4", device });
console.log(`loaded on ${device} in ${Date.now() - t0} ms`);

const texts = [
  "My name is Harry Potter and my email is harry.potter@hogwarts.edu.",
  "Please call Priya Okafor at (415) 555-0172 about invoice 88231.",
  "山田太郎さんの電話番号は090-1234-5678、メールはtaro.yamada@example.co.jpです。",
  "お届け先：東京都港区芝浦3丁目4番1号　佐藤花子様",
];
for (const t of texts) {
  const s = Date.now();
  const out = await clf(t, { aggregation_strategy: "simple" });
  console.log(`\n${t}  (${Date.now() - s} ms)`);
  for (const o of out) console.log(`  ${o.entity_group}\t${o.score.toFixed(3)}\t${JSON.stringify(o.word)}`);
}
