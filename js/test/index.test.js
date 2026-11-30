import assert from "node:assert/strict";
import { test } from "node:test";
import { detect, mask, unmask } from "../src/index.js";

test("detect finds the PII in a Japanese business text", () => {
  const text = [
    "山田太郎様",
    "お届け先：〒105-0023 東京都港区芝浦3丁目4番1号 サンライズビル502号室",
    "電話：０９０－１２３４－５６７８（日中は03-1234-5678）",
    "メール：taro.yamada@example.co.jp",
    "生年月日：1990年1月15日",
    "担当：佐藤 一郎（三浦部長の代理）",
    "面接予定者：井上 恵（1988年1月13日生）",
    "マイナンバー：1234 5678 9018",
    "振込先：みらい銀行 本店 普通 1234567",
    "カード：4111 1111 1111 1111、予備のカード番号 4993-6847-3580-1756",
    "APIキーは sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv で、パスワードはXy7#kQ2mです。",
    "社内APIキー 9f8e7d6c5b4a3210",
  ].join("\n");
  assert.deepEqual(
    detect(text).map((s) => [s.label, s.text]),
    [
      ["private_person", "山田太郎"],
      ["private_address", "〒105-0023 東京都港区芝浦3丁目4番1号 サンライズビル502号室"],
      ["private_phone", "０９０－１２３４－５６７８"],
      ["private_phone", "03-1234-5678"],
      ["private_email", "taro.yamada@example.co.jp"],
      ["private_date", "1990年1月15日"],
      ["private_person", "佐藤 一郎"],
      ["private_person", "三浦"],
      ["private_person", "井上 恵"],
      ["private_date", "1988年1月13日"],
      ["account_number", "1234 5678 9018"],
      ["account_number", "1234567"],
      ["account_number", "4111 1111 1111 1111"],
      ["account_number", "4993-6847-3580-1756"],
      ["secret", "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv"],
      ["secret", "Xy7#kQ2m"],
      ["secret", "9f8e7d6c5b4a3210"],
    ],
  );
});

test("detect leaves out text that only looks like PII", () => {
  const text =
    "会議は2024-11-29 10:00から。受付番号202411291234。お客様と皆様、担当者様へ。同様に仕様を確認。" +
    "株式会社サンプル商事様。氏名欄。Password is required. 番号4111 1111 1111 1112。マイナンバー123456789019。" +
    "ご苦労様です。直す深さまで決める。技術仕様は前回同様。連絡先は必ず書く。営業部長と担当：営業部。確認: 実験ノート。" +
    "token: string、Design Token Usage:**、APIキーは SCOPUS_API_KEY に入れる。max_token=40960、本部長と准教授。Adobe 2024/01/01版";
  assert.deepEqual(detect(text), []);
});

test("mask gives one placeholder per value, takes model spans, and unmask restores the text", () => {
  const text = "田中さんの電話は090-1234-5678です。田中さんに090-1234-5678へ折り返すよう伝えてください。担当は鈴木一郎です。";
  const name = text.indexOf("鈴木一郎");
  const spans = [...detect(text), { start: name, end: name + 4, label: "private_person" }];
  const masked = mask(text, { spans });
  assert.equal(
    masked.text,
    "[PERSON_1]さんの電話は[PHONE_1]です。[PERSON_1]さんに[PHONE_1]へ折り返すよう伝えてください。担当は[PERSON_2]です。",
  );
  assert.equal(unmask(masked.text, masked.entities), text);
  const overlapping = [
    { start: 0, end: 10, label: "private_person" },
    { start: 0, end: 4, label: "secret" },
    { start: 5, end: 20, label: "private_address" },
  ];
  assert.equal(mask("0123456789abcdefghij!", { spans: overlapping }).text, "[ADDRESS_1]!");
});

test("detect finds names and postal codes when OCR drops the colon or 〒", () => {
  const text = [
    "担当佐藤花子",
    "確認中村",
    "名義人山田太郎",
    "１００－０００１　東京都千代田区千代田１－１",
    "100-0001",
    "大阪府大阪市北区梅田1-2-3",
    "郵便番号1000001",
  ].join("\n");
  assert.deepEqual(
    detect(text).map((s) => [s.label, s.text]),
    [
      ["private_person", "佐藤花子"],
      ["private_person", "中村"],
      ["private_person", "山田太郎"],
      ["private_address", "１００－０００１　東京都千代田区千代田１－１"],
      ["private_address", "100-0001\n大阪府大阪市北区梅田1-2-3"],
      ["private_address", "1000001"],
    ],
  );
});

test("detect leaves out words after a label that only start like a surname, and bare numbers", () => {
  const text =
    "担当中野区。宛先千葉県庁。担当上野駅前店。確認中島工場。担当中山間地域。出席者全員。確認事項。作成中。" +
    "名義変更。緊急連絡先一覧。品番100-0001。注文番号123-4567。受付番号100-0001の方。";
  assert.deepEqual(detect(text), []);
});
