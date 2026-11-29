import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const hook = fileURLToPath(new URL("../bin/claude-code-hook.js", import.meta.url));

function run(prompt, sessionId) {
  const input = JSON.stringify({ session_id: sessionId, hook_event_name: "UserPromptSubmit", prompt });
  return spawnSync(process.execPath, [hook], { input, encoding: "utf8" });
}

test("the hook blocks a prompt with PII and lets the same prompt through when it is sent again", () => {
  const session = randomUUID();
  const first = run("折り返しは090-1234-5678にお願いします", session);
  assert.equal(first.status, 0, first.stderr);
  const output = JSON.parse(first.stdout);
  assert.equal(output.decision, "block");
  assert.match(output.reason, /電話番号：090-1234-5678/);
  const second = run("折り返しは090-1234-5678にお願いします", session);
  assert.deepEqual([second.status, second.stdout], [0, ""]);
});

test("the hook lets a prompt with only a name through by default", () => {
  const r = run("田中さんへの返信を書いて", randomUUID());
  assert.deepEqual([r.status, r.stdout], [0, ""]);
});
