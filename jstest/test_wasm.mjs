// ブラウザと同じ WebAssembly 版の ONNX Runtime（onnxruntime-web）でモデルを動かす。
import fs from "node:fs";
import * as ort from "onnxruntime-web";
import { AutoTokenizer, env } from "@huggingface/transformers";

env.allowRemoteModels = false;
env.localModelPath = "/home/claude/pf-small/";
const path = process.argv[2] || "/home/claude/pf-small/jsmodel/onnx/model_q4.onnx";
ort.env.wasm.numThreads = 1;

const tok = await AutoTokenizer.from_pretrained("jsmodel");
const cfg = JSON.parse(fs.readFileSync("/home/claude/pf-small/jsmodel/config.json"));
const t0 = Date.now();
const sess = await ort.InferenceSession.create(fs.readFileSync(path), { executionProviders: ["wasm"] });
console.log(`wasm session ready in ${Date.now() - t0} ms`);

const texts = [
  "山田太郎さんの電話番号は090-1234-5678、メールはtaro.yamada@example.co.jpです。",
  "Please call Priya Okafor at (415) 555-0172.",
];
const dump = {};
for (const t of texts) {
  const ids = tok.encode(t, { add_special_tokens: false });
  const input_ids = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
  const attention_mask = new ort.Tensor("int64", BigInt64Array.from(ids.map(() => 1n)), [1, ids.length]);
  const s = Date.now();
  const out = await sess.run({ input_ids, attention_mask });
  const lg = out.logits.data;
  const labels = [];
  for (let i = 0; i < ids.length; i++) {
    let best = 0;
    for (let c = 1; c < 33; c++) if (lg[i * 33 + c] > lg[i * 33 + best]) best = c;
    labels.push(best);
  }
  dump[t] = { ids, logits: Array.from(lg) };
  const pieces = ids.map((id, i) => `${tok.decode([id])}/${cfg.id2label[labels[i]]}`).filter((p) => !p.endsWith("/O"));
  console.log(`${t} (${Date.now() - s} ms)\n  ${pieces.join("  ")}`);
}
fs.writeFileSync("/home/claude/pf-small/out/wasm_dump.json", JSON.stringify(dump));
