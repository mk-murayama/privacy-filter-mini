# privacy-filter-mini（JavaScript）

Find and mask Japanese and English PII on your machine before text goes to an AI. Rules only, no dependencies.

社外のAIに文章を送る前に、日本語と英語の個人情報や秘密情報を手元で見つけて仮名に置き換えるライブラリです。正規表現、検査数字、語の一覧で判定します。依存パッケージはありません。Claude Code に入力した文を送信前に止める hook も入っています。

Node.js 20以上で動きます（テストは20.20.0と25.6.1で実行）。

このリポジトリのONNXモデルは使いません。ラベルは OpenAI Privacy Filter と同じ8種類なので、モデルが見つけた範囲も `mask` に渡して一緒に伏せられます。

## 使い方

```bash
npm install privacy-filter-mini
```

```js
import { detect, mask, unmask } from "privacy-filter-mini";

const text = "山田太郎様の電話は090-1234-5678、メールはtaro.yamada@example.co.jpです。";

detect(text);
// [
//   { start: 0, end: 4, label: "private_person", text: "山田太郎" },
//   { start: 9, end: 22, label: "private_phone", text: "090-1234-5678" },
//   { start: 27, end: 52, label: "private_email", text: "taro.yamada@example.co.jp" }
// ]

const masked = mask(text);
masked.text;
// "[PERSON_1]様の電話は[PHONE_1]、メールは[EMAIL_1]です。"
masked.entities;
// [
//   { placeholder: "[PERSON_1]", label: "private_person", text: "山田太郎" },
//   { placeholder: "[PHONE_1]", label: "private_phone", text: "090-1234-5678" },
//   { placeholder: "[EMAIL_1]", label: "private_email", text: "taro.yamada@example.co.jp" }
// ]

// AIの返答に入っている仮名を元の値に戻す
unmask("[PERSON_1]様には[PHONE_1]へ折り返します。", masked.entities);
// "山田太郎様には090-1234-5678へ折り返します。"
```

## API

### `detect(text, options?)`

`text` の中の個人情報を `{ start, end, label, text }` の配列にして、前から順に返します。`start` と `end` は元の文字列での位置です。重なった範囲は1つにまとめます。全角の英数字（０９０－１２３４－５６７８）も半角と同じように拾います。

| オプション | 型 | 既定値 | 内容 |
|---|---|---|---|
| `labels` | `Label[]` | 8種類すべて | 拾うラベル |

### `mask(text, options?)`

個人情報を `[PHONE_1]` のような仮名に置き換えて、`{ text, entities }` を返します。同じラベルの同じ値には同じ仮名を付けます。

| オプション | 型 | 既定値 | 内容 |
|---|---|---|---|
| `labels` | `Label[]` | 8種類すべて | 伏せるラベル |
| `spans` | `{ start, end, label }[]` | `detect(text)` の結果 | 伏せる範囲 |

`spans` を渡すと、ルールの代わりにその範囲を伏せます。ルールとモデルの両方の結果を伏せるときは `[...detect(text), ...modelSpans]` を渡します。重なった範囲は1つにまとめ、ラベルはその中で一番長い範囲のものにします。`start` と `end` が整数でない範囲、`start` が `end` 以上の範囲、`text` からはみ出す範囲は無視します。

### `unmask(text, entities)`

`text` の中の仮名を、`mask` が返した `entities` を使って元の値に戻します。`entities` にない仮名はそのまま残します。

### `LABELS`

8種類のラベルの配列です。

## 拾うもの

| ラベル | 仮名 | ルールで拾うもの |
|---|---|---|
| `private_person` | `[PERSON_n]` | 敬称（さん、様、氏、先生など）や役職（社長、部長、教授など）の前の名前。「氏名：」「担当：」などの項目名の後にある、よくある名字（167件）で始まる名前。OCR が「：」を落とした「担当佐藤花子」のような書き方も拾う（名字のすぐ後が「区」「県」「駅」「工場」などのものは除く）。Mr.、Ms.、Dr. などの後の英語の名前 |
| `private_address` | `[ADDRESS_n]` | 〒付きの郵便番号と、「郵便番号」の後の7桁。都道府県か市区町村から始まり、算用数字の番地まで続く住所と、その直前の郵便番号（〒がなくても「100-0001」の形なら含める） |
| `private_email` | `[EMAIL_n]` | メールアドレス |
| `private_phone` | `[PHONE_n]` | 日本の電話番号（+81で始まるものを含む）と北米の電話番号 |
| `private_url` | `[URL_n]` | なし。`spans` で渡す範囲のためのラベル |
| `private_date` | `[DATE_n]` | 「生年月日」「誕生日」「DOB」などの後の日付。「1990年1月15日生まれ」の日付 |
| `account_number` | `[ACCOUNT_n]` | 検査数字が合うマイナンバー（区切りか「マイナンバー」などの語があるもの）。Luhn の検査が合う13〜19桁の番号と、「カード」などの後の14〜19桁の番号。「口座」「普通」などの後の6〜8桁の番号 |
| `secret` | `[SECRET_n]` | 秘密鍵（PEM）。`sk-ant-`、`ghp_`、`AKIA` などで始まるトークン。「パスワード」「password」などの後の4文字以上と、「APIキー」「token」などの後の8文字以上の文字列。ただし `process.env.API_KEY` や `SCOPUS_API_KEY` のようなコードと、`required` のような普通の単語は除く |

## 精度

`npm run eval` は、リポジトリの `data/synth.json`（`gen_data.py` が作った架空の業務文4,400件）で次の表を出します。ルールはこの業務文の書式を見ながら書いたので、表の値は実際の文書での精度の見込みにはなりません。

- 拾えた割合：正解の範囲のうち、検出した範囲と重なったものの割合。完全一致は位置まで同じものの割合
- 当たった割合：検出した範囲のうち、正解の範囲と重なったものの割合。「-」は検出が0件

| 言語 | ラベル | 正解の数 | 拾えた割合（重なり） | 拾えた割合（完全一致） | 当たった割合（重なり） |
|---|---|---|---|---|---|
| en | account_number | 395 | 0.286 | 0.286 | 1.000 |
| en | private_address | 413 | 0.000 | 0.000 | - |
| en | private_date | 319 | 0.665 | 0.665 | 1.000 |
| en | private_email | 491 | 1.000 | 1.000 | 1.000 |
| en | private_person | 2245 | 0.098 | 0.098 | 1.000 |
| en | private_phone | 435 | 1.000 | 1.000 | 1.000 |
| en | private_url | 225 | 0.000 | 0.000 | - |
| en | secret | 316 | 0.861 | 0.861 | 1.000 |
| ja | account_number | 636 | 1.000 | 1.000 | 1.000 |
| ja | private_address | 1056 | 1.000 | 1.000 | 1.000 |
| ja | private_date | 635 | 0.792 | 0.792 | 1.000 |
| ja | private_email | 1050 | 1.000 | 1.000 | 1.000 |
| ja | private_person | 5054 | 0.769 | 0.761 | 1.000 |
| ja | private_phone | 1213 | 1.000 | 1.000 | 1.000 |
| ja | private_url | 197 | 0.000 | 0.000 | - |
| ja | secret | 653 | 0.939 | 0.936 | 1.000 |

URLと英語の住所はルールの対象外です。英語の人名は Mr. などが付いたものだけを拾います。`mask` した文を `unmask` すると、4,400件すべてで元の文に戻りました。

## Claude Code の hook

`bin/claude-code-hook.js` は Claude Code の UserPromptSubmit hook です。入力した文に個人情報らしい文字列があれば、Claude に渡す前に送信を止めて、見つけたものを表示します。誤検出のときや、そのまま送りたいときは、同じ文をもう一度送ると通ります。Claude Code 2.1.332 の `claude -p` で、止めることと、同じセッションで送り直すと通ることを確かめました。

### 設定

hook のコマンドを入れます。

```bash
npm install -g privacy-filter-mini
```

Claude Code の設定ファイルに次を足します。

```json
{
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "privacy-filter-mini-guard",
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

| 設定ファイル | 効く範囲 |
|---|---|
| `~/.claude/settings.json` | 自分のすべてのプロジェクト |
| `.claude/settings.json` | そのプロジェクト（リポジトリに commit して共有できる） |
| `.claude/settings.local.json` | そのプロジェクト（自分の手元だけ） |

`"onFailure": "block"` を付けると、hook が起動できないときや失敗したとき、時間切れのときにも送信を止めます（Claude Code v2.1.295以降）。付けないと、そのときの文はそのまま Claude に渡ります。

Claude Code が `privacy-filter-mini-guard` を見つけられないときは、`npm prefix -g` が示すフォルダの `bin/privacy-filter-mini-guard` を絶対パスで書いてください（macOS と Linux）。

Claude Code を使わずに試すときは、Claude Code が渡すのと同じ形の JSON を標準入力に渡します。

```bash
echo '{"session_id":"try","prompt":"折り返しは090-1234-5678にお願いします"}' | privacy-filter-mini-guard
```

1回目は次のように出力して止めます。同じコマンドをもう一度実行すると、何も出力せずに終わります（通す）。

```json
{"decision":"block","reason":"個人情報らしい文字列があるため、送信を止めました。\n- 電話番号：090-1234-5678\n伏せてから送り直してください。このまま送る場合は、同じ文をもう一度送信してください。"}
```

### 見る種類

既定では人名（`private_person`）を除く7種類を見ます。人名は「田中さんへの返信を書いて」のような普通の依頼にもよく出るためです。設定の `command` に `--labels` を付けると変えられます。

```bash
privacy-filter-mini-guard --labels all
privacy-filter-mini-guard --labels private_phone,private_email,secret
```

`all` は8種類すべてです。知らないラベルを指定すると、エラーを出して終了コード1で終わります。`"onFailure": "block"` を付けていれば、このときも送信は止まります。

### 注意

- 送信を止めるだけです。UserPromptSubmit hook は送る文を書き換えられないので、伏せ字にして送ることはできません。
- 止めた文も、Claude Code の会話の記録（transcript）や入力履歴に残ることがあります。
- 予約タスクやバックグラウンドのサブエージェントの報告など、自分で入力していない文でも UserPromptSubmit hook は呼ばれます。この hook はそれらの文も同じように検査します。
- クラウドのセッション（Claude Code on the web）は手元の `~/.claude/settings.json` を読みません。そこに書いた設定はクラウドでは効きません。
- 再送を見分けるために、止めた文の SHA-256 を一時フォルダ（`os.tmpdir()` の下の `privacy-filter-mini-guard`）に保存します。文そのものは保存しません。

## 制限

- 敬称・役職・項目名のない人名は拾いません。カタカナの名前は「ジョン・スミス」のように・で区切ったものだけです。
- 余分に拾うことがあります。たとえば「田中本部長」からは「田中本」を人名として拾います。
- 住所は算用数字の番地まで書いたものだけを拾います。都道府県から始まらない住所は「3丁目4」か「3-1-1」の形の番地が必要です。漢数字だけの番地（一丁目四番一号）や英語の住所は拾いません。
- 区切りのない固定電話の番号（0312345678）は拾いません。
- URLはルールの対象外です。
- 元の文に `[PHONE_1]` のような仮名と同じ形の文字列があると、`unmask` はそれも置き換えます。
- 正解を付けた評価は、上の架空の業務文でしかしていません。

## テスト

```bash
git clone https://github.com/mk-murayama/privacy-filter-mini.git
cd privacy-filter-mini/js
npm test       # node --test（1件10秒まで）
npm run eval   # 上の精度の表を出す
```

## ライセンス

Apache License 2.0。全文は `LICENSE` にあります。
