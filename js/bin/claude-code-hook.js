#!/usr/bin/env node
// Claude Code UserPromptSubmit hook. It stops a prompt that contains PII before Claude sees it.
// Sending the same prompt again lets it through, so a false alarm costs one resend.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { LABELS, detect } from "../src/index.js";

const NAMES = {
  private_person: "人名",
  private_address: "住所",
  private_email: "メールアドレス",
  private_phone: "電話番号",
  private_url: "個人のURL",
  private_date: "生年月日",
  account_number: "口座・カード・個人番号",
  secret: "パスワード・APIキー",
};

const labels = parseLabels(process.argv.slice(2));
const input = JSON.parse(readFileSync(0, "utf8"));
const prompt = typeof input.prompt === "string" ? input.prompt : "";
const found = detect(prompt, { labels });

if (found.length > 0) {
  const dir = join(tmpdir(), "privacy-filter-mini-guard");
  const file = join(dir, String(input.session_id ?? "default").replace(/[^\w-]/g, "_"));
  const hash = createHash("sha256").update(prompt).digest("hex");
  if (readText(file) === hash) {
    rmSync(file, { force: true });
  } else {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeFileSync(file, hash);
    const lines = found.slice(0, 10).map((s) => "- " + NAMES[s.label] + "：" + shorten(s.text));
    if (found.length > 10) lines.push("- ほか" + (found.length - 10) + "件");
    const reason = [
      "個人情報らしい文字列があるため、送信を止めました。",
      ...lines,
      "伏せてから送り直してください。このまま送る場合は、同じ文をもう一度送信してください。",
    ].join("\n");
    process.stdout.write(JSON.stringify({ decision: "block", reason }));
  }
}

function parseLabels(args) {
  const i = args.indexOf("--labels");
  if (i === -1) return LABELS.filter((l) => l !== "private_person");
  if (args[i + 1] === "all") return LABELS;
  const wanted = (args[i + 1] ?? "").split(",").filter(Boolean);
  if (wanted.length === 0 || wanted.some((l) => !LABELS.includes(l))) {
    process.stderr.write("--labels には all か、次の値をカンマ区切りで指定してください: " + LABELS.join(", ") + "\n");
    process.exit(1);
  }
  return wanted;
}

function readText(file) {
  try {
    return readFileSync(file, "utf8");
  } catch (e) {
    if (e.code === "ENOENT") return "";
    throw e;
  }
}

function shorten(s) {
  const line = s.replace(/\s+/g, " ");
  return line.length > 40 ? line.slice(0, 40) + "…" : line;
}
