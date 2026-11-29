import { findSpans } from "./rules.js";

// The labels of OpenAI Privacy Filter, so spans from the model and from the rules share one shape.
export const LABELS = Object.freeze([
  "private_person",
  "private_address",
  "private_email",
  "private_phone",
  "private_url",
  "private_date",
  "account_number",
  "secret",
]);

const TAGS = {
  private_person: "PERSON",
  private_address: "ADDRESS",
  private_email: "EMAIL",
  private_phone: "PHONE",
  private_url: "URL",
  private_date: "DATE",
  account_number: "ACCOUNT",
  secret: "SECRET",
};

export function detect(text, options = {}) {
  return pick(findSpans(text), options.labels).map((s) => ({ ...s, text: text.slice(s.start, s.end) }));
}

export function mask(text, options = {}) {
  const spans = options.spans
    ? pick(options.spans.filter((s) => isSpanOf(s, text)), options.labels)
    : detect(text, options);
  const entities = [];
  const byValue = new Map();
  const counts = {};
  let out = "";
  let pos = 0;
  for (const s of spans) {
    const value = text.slice(s.start, s.end);
    const key = s.label + "\n" + value;
    let entity = byValue.get(key);
    if (!entity) {
      const tag = TAGS[s.label] ?? "PII";
      counts[tag] = (counts[tag] ?? 0) + 1;
      entity = { placeholder: "[" + tag + "_" + counts[tag] + "]", label: s.label, text: value };
      byValue.set(key, entity);
      entities.push(entity);
    }
    out += text.slice(pos, s.start) + entity.placeholder;
    pos = s.end;
  }
  return { text: out + text.slice(pos), entities };
}

export function unmask(text, entities) {
  const values = new Map(entities.map((e) => [e.placeholder, e.text]));
  return text.replace(/\[[A-Z]+_\d+\]/g, (p) => values.get(p) ?? p);
}

// Keeps spans with the wanted labels and merges overlapping spans, so no detected character is
// left unmasked. A merged span takes the label of the longest span in it.
function pick(spans, labels) {
  const sorted = spans
    .filter((s) => !labels || labels.includes(s.label))
    .sort((a, b) => a.start - b.start || b.end - a.end);
  const merged = [];
  for (const s of sorted) {
    const last = merged[merged.length - 1];
    if (!last || s.start >= last.end) {
      merged.push({ start: s.start, end: s.end, label: s.label, longest: s.end - s.start });
      continue;
    }
    if (s.end - s.start > last.longest) Object.assign(last, { label: s.label, longest: s.end - s.start });
    last.end = Math.max(last.end, s.end);
  }
  return merged.map(({ start, end, label }) => ({ start, end, label }));
}

function isSpanOf(s, text) {
  return Number.isInteger(s.start) && Number.isInteger(s.end) && s.start >= 0 && s.start < s.end && s.end <= text.length;
}
