// Rules that find Japanese and English PII with regular expressions and check digits.
// They run on normalize(text), which maps each UTF-16 unit to one unit, so the offsets
// they return are also offsets in the original text.

const KANJI = "\u3400-\u9FFF\uF900-\uFAFF々〆ヵヶ";
const PREFECTURE =
  "北海道|東京都|京都府|大阪府|(?:青森|岩手|宮城|秋田|山形|福島|茨城|栃木|群馬|埼玉|千葉|神奈川|新潟|富山|石川|" +
  "福井|山梨|長野|岐阜|静岡|愛知|三重|滋賀|兵庫|奈良|和歌山|鳥取|島根|岡山|広島|山口|徳島|香川|愛媛|高知|福岡|" +
  "佐賀|長崎|熊本|大分|宮崎|鹿児島|沖縄)県";
// Town names leave out particles such as は and を, so a match ends with the address
// instead of running on into the sentence.
const TOWN = "(?:(?![はをにでがへも])[" + KANJI + "ァ-ヴーぁ-ゖ])";
// A city name is kanji or katakana, or one of the cities written in hiragana. Any hiragana
// would let a match start at a particle, as in から福岡市.
const CITY =
  "(?:さいたま|つくばみらい|つくば|いわき|ひたちなか|かすみがうら|みどり|みよし|あま|うきは|えびの|むつ|あわら|" +
  "かほく|たつの|いすみ|[" + KANJI + "ァ-ヴー]{1,5}?)";
const POSTAL = /〒 ?\d{3}-?\d{4}/.source;
// OCR often drops 〒, so before a prefecture or a city a bare 100-0001 still counts as a postal code.
// The hyphen is required then, and the guard keeps it from starting inside a phone number.
const POSTAL_PREFIX = "(?:" + POSTAL + "|(?<![\\d-])\\d{3}-\\d{4})\\s?";
const BLOCK = /\d{1,5}(?:丁目|番地|番|号|-)(?:\d{1,5}(?:丁目|番地|番|号|-)?){0,3}/.source;
const ROOM = /(?: ?[^\s\d、。,「」『』()]{1,20}?\d{1,5}(?:号室|階|F))?/.source;
const DATE =
  /(?:(?:明治|大正|昭和|平成|令和) ?(?:\d{1,2}|元)年 ?\d{1,2}月 ?\d{1,2}日|\d{4}年 ?\d{1,2}月 ?\d{1,2}日|\d{4}[\/.-]\d{1,2}[\/.-]\d{1,2}|\d{1,2}\/\d{1,2}\/\d{4}|(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4})/
    .source;
// An English keyword may end a variable name (DB_PASSWORD=…) but not a longer word (mytoken).
// A Japanese keyword may follow anything, as in DBパスワード.
const PASSWORD_WORDS = "(?:パスワード|暗証番号|パスコード|パスフレーズ|(?<![A-Za-z0-9])(?:password|passwd|passcode|passphrase))";
const KEY_WORDS =
  "(?:APIキー|アクセストークン|トークン|シークレット|秘密鍵|(?<![A-Za-z0-9])(?:api[ _-]?key|access[ _-]?token|" +
  "auth[ _-]?token|secret[ _-]?key|private[ _-]?key|token|secret))";
const QUOTE = /[「"'\x60]?/.source;
const TRAILING_PUNCTUATION = /[.,;:)\]}>"'*\x60]+$/;
// A name does not start with 号, 番, 階 or 室, which end a street or room number (…10番1号　坂本香織様).
const NAME = "(?![号番階室])[" + KANJI + "]{1,4}(?: ?[" + KANJI + "]{1,4})?";
// Bounded so that a long run of katakana and ・ can't make the regex backtrack for long.
const KATAKANA_NAME = "[ァ-ヴー]{2,10}(?:・[ァ-ヴー]{2,10}){1,3}";
const HONORIFICS = "さん|さま|ちゃん|くん|様|氏|殿|君|先生";
const TITLES =
  "副社長|社長|専務|常務|取締役|副部長|本部長|部長|課長|係長|主任|室長|所長|支店長|工場長|店長|次長|理事長|会長|" +
  "准教授|教授|講師|弁護士|税理士|会計士|弁理士";
// Labels in forms and lists that a name follows, as in 氏名：山田太郎. A few of them also take は,
// as in 名義は山口美咲. The others don't, since 連絡先は必ず… is common in plain sentences.
const NAME_LABELS =
  "氏名|お名前|名前|名義人?|担当者?|出席者|参加者|欠席者|予定者|申込者|申請者|応募者|契約者|依頼者|購入者|責任者|" +
  "代表者|作成者|作成|確認者?|承認者?|退職者|入社者|緊急連絡先|連絡先|宛名|宛先|差出人|送信者|受取人|患者名?|" +
  "利用者名?|ご依頼主";
const NAME_LABELS_WITH_WA = "氏名|お名前|名前|名義人?|宛名|担当者?";
// Labels that a name may follow with nothing between them, as in 担当佐藤花子 when OCR drops the colon.
// Bare 連絡先 is left out, since a phone number or a company usually follows it. A name here must
// still start with a common surname, which keeps out 確認中, 作成日 and 緊急連絡先一覧.
const TIGHT_NAME_LABELS =
  "氏名|お名前|名前|担当者?|出席者|参加者|欠席者|予定者|申込者|申請者|応募者|契約者|依頼者|購入者|責任者|代表者|" +
  "作成者?|確認者?|承認者|宛名|宛先|差出人|送信者|受取人|ご依頼主|名義人?|緊急連絡先";
// Place and organization words such as 中野区, 千葉県庁, 上野駅, 中西部, 中山間 and 中島工場 start
// like a surname, so a name with one of these right after the surname is not taken.
const AFTER_SURNAME_NOT_NAME = "都道府県市区郡町村駅線局署港庁部課係間工支店社所";
// A name after a label ends before the next label (作成：佐々木　確認：…) and before 様 or 氏,
// and does not stop inside a run of kanji.
const LABELED_NAME =
  "[" + KANJI + "]{1,4}(?: ?(?!(?:" + NAME_LABELS + ")(?:は|:| ))[" + KANJI + "]{1,4})?" +
  "(?<![様氏殿君])(?:(?=[様氏殿君])|(?![" + KANJI + "]))";
// Common surnames of two or more kanji. A name after a label must start with one of them,
// because in notes such as 確認: 実験ノート the word after the label is not a name.
const SURNAMES = (
  "佐藤 鈴木 高橋 田中 伊藤 渡辺 渡邉 渡部 山本 中村 小林 加藤 吉田 山田 佐々木 山口 松本 井上 木村 斎藤 斉藤 " +
  "清水 山崎 池田 橋本 阿部 石川 山下 中島 石井 小川 前田 岡田 長谷川 藤田 後藤 近藤 村上 遠藤 青木 坂本 福田 " +
  "太田 西村 藤井 金子 岡本 藤原 中野 三浦 原田 中川 松田 竹内 小野 田村 中山 和田 石田 森田 上田 内田 柴田 " +
  "酒井 宮崎 横山 高木 安藤 宮本 大野 小島 谷口 今井 工藤 高田 増田 丸山 杉山 村田 大塚 新井 小山 平野 藤本 " +
  "河野 上野 野口 武田 松井 千葉 岩崎 菅原 木下 久保 佐野 野村 松尾 市川 菊地 菊池 杉本 古川 大西 島田 水野 " +
  "桜井 高野 吉川 山内 西田 飯田 西川 小松 北村 安田 五十嵐 川口 平田 中田 久保田 服部 岩田 土屋 川崎 本田 " +
  "樋口 秋山 永井 中西 吉村 川上 石原 大橋 松岡 馬場 浅野 荒木 大久保 野田 小沢 田辺 川村 星野 黒田 尾崎 望月 " +
  "永田 熊谷 内藤 松浦 早川 荒井 北川 大石 高山 片山 坂口 宮田 小池 西山 原口 武藤 大島 堀内 島崎 森本 前川"
).split(" ");

// Words in the place of a name that are not names.
const NOT_NAMES = new Set(
  (
    "皆 皆々 客 主人 奥 旦那 父 母 兄 姉 弟 妹 祖父 祖母 子 息子 娘 嫁 婿 孫 親 親御 大家 家主 店員 店主 運転手 " +
    "医者 医師 看護師 患者 利用者 会員 関係者 担当 担当者 先方 業者 家族 本人 相手 先輩 後輩 同僚 上司 部下 生徒 " +
    "学生 児童 社員 職員 隊員 委員 議員 選手 監督 教授 博士 社長 副社長 専務 常務 取締役 部長 副部長 課長 係長 主任 " +
    "店長 院長 校長 所長 室長 局長 会長 次長 理事 理事長 議長 市長 町長 村長 区長 知事 大臣 首相 総理 代表 御社 " +
    "貴社 弊社 当社 本社 各位 神 仏 王 姫 王子 王女 殿下 陛下 閣下 女将 大将 親方 師匠 和尚 住職 坊主 坊 屋 殿 同 " +
    "仕 模 多 一 異 有 貴 左 彼 両 諸 某 宮 御 主 細 暴 名 若 様 方 先 上 俺 私 僕 自分 先様 前 元 新 旧 現 副 全 " +
    "各 当該 歴代 初代 女性 男性 未定 不明 調整中 募集中 空席 全員 各自 同上 上記 下記 以下 別途 個別 本 支 部 課 " +
    "准 社外 名誉 客員 非常勤 専任 外部 顧問"
  ).split(" "),
);
// Endings of organization names and titles, as in 株式会社サンプル商事様 and 営業部長様.
const NOT_NAME_ENDINGS = (
  "会社 商事 物産 工業 銀行 保険 電機 物流 産業 製作所 建設 不動産 病院 医院 法人 協会 組合 大学 学校 役所 役場 " +
  "事務所 支店 本店 本社 営業所 本部 部署 窓口 社長 部長 課長 係長 店長 院長 校長 所長 室長 局長 会長 次長 担当 " +
  "担当者 関係者 利用者 会員 社員 職員 委員 議員 先生 教授 選手 監督 市長 知事 大臣 業者"
).split(" ");
const DEPARTMENT =
  /^(?:営業|総務|人事|経理|開発|企画|広報|法務|技術|製造|品質|購買|財務|情報|事業|経営|管理|業務|研究|設計|生産|物流|販売|商品|海外|国内|第[一二三四五六七八九十\d]+)+(?:本部|本|部|課|室|係|グループ|チーム)?$/;
const KANJI_CHAR = new RegExp("[" + KANJI + "]");

const RULES = [
  { label: "secret", re: /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g },
  {
    label: "secret",
    re: /(?<![A-Za-z0-9_-])(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abposr]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{30,}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})/g,
  },
  {
    label: "secret",
    re: new RegExp(PASSWORD_WORDS + "\\s*(?:は|:|=|\\bis\\b)\\s*" + QUOTE + "([!-~]{4,})", "dgi"),
    group: 1,
    trim: TRAILING_PUNCTUATION,
    check: isSecret,
  },
  {
    label: "secret",
    re: new RegExp(KEY_WORDS + "(?:\\s*(?:は|:|=|\\bis\\b)\\s*|\\s+)" + QUOTE + "([!-~]{8,})", "dgi"),
    group: 1,
    trim: TRAILING_PUNCTUATION,
    check: isSecret,
  },
  {
    label: "private_email",
    re: /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g,
    // A word typed right after the address, as in taro@example.co.jpAPIキー, is not part of it.
    trim: /(?<=\.[a-z]{2,})[A-Z][A-Za-z]*$/,
  },
  {
    label: "private_phone",
    re: /(?<![\d-])(?:\+81[- ]?(?:\(0\))?\d{1,4}[- ]?\d{1,4}[- ]?\d{3,4}|\(0\d{1,4}\) ?\d{1,4}-\d{3,4}|0\d{1,4}[- ]\d{1,4}[- ]\d{3,4}|0[5789]0\d{8})(?![\d-])/g,
    check: isJapanesePhone,
  },
  { label: "private_phone", re: /(?<![\d-])(?:\+1[- ]?)?(?:\(\d{3}\) ?|\d{3}[-. ])\d{3}[-. ]\d{4}(?![\d-])/g },
  { label: "private_address", re: new RegExp(POSTAL, "g") },
  {
    label: "private_address",
    re: new RegExp("(?:" + POSTAL_PREFIX + ")?(?:" + PREFECTURE + ")" + TOWN + "{1,15}?" + BLOCK + ROOM, "g"),
  },
  {
    label: "private_address",
    re: new RegExp(
      "(?:" + POSTAL_PREFIX + ")?" + CITY + "[市区町村]" + TOWN +
        "{0,12}?\\d{1,5}(?:丁目\\d{1,5}|-\\d{1,5}-\\d{1,5})(?:(?:番地|番|号|-)\\d{0,5})*" + ROOM,
      "g",
    ),
  },
  // The guards around the digits keep a rule from matching part of a longer run such as a card number.
  { label: "account_number", re: /(?<![\d-]|\d )\d{4}[- ]?\d{4}[- ]?\d{4}(?![\d-]| \d)/g, check: isMyNumber },
  { label: "account_number", re: /(?<![\d-]|\d )(?:\d[ -]?){12,18}\d(?![\d-]| \d)/g, check: isCardNumber },
  {
    label: "account_number",
    re: /(?:カード番号|クレジットカード|カード|card (?:number|no\.?))[^\d\n]{0,8}?((?:\d[ -]?){13,18}\d)(?![\d-])/dgi,
    group: 1,
  },
  {
    label: "account_number",
    re: /(?:口座番号|口座|普通預金|当座預金|普通|当座|account (?:number|no\.?))[^\d\n]{0,8}?(\d{6,8})(?![\d-])/dgi,
    group: 1,
  },
  {
    label: "private_date",
    // An English keyword starts a word, so the dob in Adobe and the born in stubborn do not count.
    re: new RegExp(
      "(?:生年月日|誕生日|生まれ|(?<![A-Za-z])(?:date of birth|birth ?date|birthday|DOB|born(?: on)?))" +
        "[^\\d\\n]{0,8}?(" + DATE + ")",
      "dgi",
    ),
    group: 1,
  },
  // 生 alone after a date, as in （1990年1月15日生）, but not in words such as 生産.
  { label: "private_date", re: new RegExp("(" + DATE + ") ?生(?:まれ|(?![" + KANJI + "]))", "dg"), group: 1 },
  {
    label: "private_person",
    re: new RegExp(
      "((?<![" + KANJI + "])" + NAME + "|(?<![ァ-ヴー])" + KATAKANA_NAME + ")(" + HONORIFICS + ")",
      "dg",
    ),
    group: 1,
    check: isNameBeforeHonorific,
  },
  {
    label: "private_person",
    // The longest name wins, so 山本部長 is 山本 and 部長. 田中本部長 then comes out as 田中本.
    re: new RegExp("((?<![" + KANJI + "])" + NAME + ")(?:" + TITLES + ")", "dg"),
    group: 1,
    check: isNameWord,
  },
  {
    label: "private_person",
    re: new RegExp(
      "(?:(?:" + NAME_LABELS + ")(?::| )|(?:" + NAME_LABELS_WITH_WA + ")は)\\s*(" + LABELED_NAME + "|" +
        KATAKANA_NAME + "(?![ァ-ヴー]))",
      "dg",
    ),
    group: 1,
    check: isLabeledName,
  },
  {
    label: "private_person",
    re: new RegExp("(?:" + TIGHT_NAME_LABELS + ")(" + LABELED_NAME + "|" + KATAKANA_NAME + "(?![ァ-ヴー]))", "dg"),
    group: 1,
    check: isTightLabeledName,
  },
  {
    label: "private_address",
    re: /(?:郵便番号|postal code|zip(?: code)?)[^\d\n]{0,4}?(\d{3}-?\d{4})(?![\d-])/dgi,
    group: 1,
  },
  { label: "private_person", re: /\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.? ([A-Z][a-z]+(?: [A-Z][a-z]+)?)/dg, group: 1 },
];

export function findSpans(text) {
  const norm = normalize(text);
  const spans = [];
  for (const rule of RULES) {
    for (const m of norm.matchAll(rule.re)) {
      let [start, end] = rule.group ? m.indices[rule.group] : [m.index, m.index + m[0].length];
      if (rule.trim) end = start + norm.slice(start, end).replace(rule.trim, "").length;
      if (!rule.check || rule.check(norm.slice(start, end), norm, start, m)) spans.push({ start, end, label: rule.label });
    }
  }
  return spans;
}

const DASHES = "‐‑‒–—―−";

// Folds full-width ASCII, the ideographic space and dash variants to ASCII, one unit for one unit.
export function normalize(text) {
  const chars = [];
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c >= 0xff01 && c <= 0xff5e) chars.push(String.fromCharCode(c - 0xfee0));
    else if (c === 0x3000) chars.push(" ");
    else if (DASHES.includes(text[i])) chars.push("-");
    else chars.push(text[i]);
  }
  // ー between digits is a hyphen typed in Japanese input mode, as in 090ー1234ー5678.
  for (let i = 1; i < chars.length - 1; i++) {
    if ((chars[i] === "ー" || chars[i] === "ｰ") && isDigit(chars[i - 1]) && isDigit(chars[i + 1])) chars[i] = "-";
  }
  return chars.join("");
}

function isDigit(ch) {
  return ch >= "0" && ch <= "9";
}

function isJapanesePhone(value) {
  let digits = value.replace(/\D/g, "");
  if (value.startsWith("+81")) digits = "0" + digits.slice(2).replace(/^0/, "");
  return digits.length === 10 || (digits.length === 11 && /^0(?:[5789]0|800)/.test(digits));
}

function isMyNumber(value, text, start) {
  const d = value.replace(/\D/g, "");
  let sum = 0;
  for (let n = 1; n <= 11; n++) sum += Number(d[11 - n]) * (n <= 6 ? n + 1 : n - 5);
  const check = sum % 11 <= 1 ? 0 : 11 - (sum % 11);
  if (check !== Number(d[11])) return false;
  // One random 12-digit number in eleven passes the check digit, so also ask for separators
  // or a keyword in front, which a timestamp such as 202411291234 does not have.
  return /[- ]/.test(value) || /マイナンバー|個人番号|my ?number/i.test(text.slice(Math.max(0, start - 20), start));
}

function isCardNumber(value) {
  const d = value.replace(/\D/g, "");
  if (d.length < 13 || d.length > 19) return false;
  let sum = 0;
  for (let i = 0; i < d.length; i++) {
    const x = Number(d[d.length - 1 - i]);
    sum += i % 2 === 1 ? (x * 2 > 9 ? x * 2 - 9 : x * 2) : x;
  }
  return sum % 10 === 0;
}

// Words such as "required" and code such as process.env.API_KEY, SCOPUS_API_KEY or getToken()
// are not secrets.
function isSecret(value) {
  if (value.length < 4 || /\$\{|[([{]/.test(value) || /^\$[A-Za-z_]\w*$/.test(value)) return false;
  if (/^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$/.test(value) || /^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$/.test(value)) return false;
  if (/[^A-Za-z]/.test(value)) return true;
  return value.length >= 8 && /[a-z]/.test(value) && (value.slice(1).match(/[A-Z]/g) ?? []).length >= 2;
}

function isNameBeforeHonorific(name, text, start, m) {
  const honorific = m[2];
  const next = text[m.index + m[0].length] ?? "";
  // お and ご make polite words, not names: お客様, ご苦労様, お父さん.
  const previous = start > 0 ? text[start - 1] : "";
  if (previous === "お" || previous === "ご") return false;
  // 深さまで is 深さ and まで.
  if (honorific === "さま" && next === "で") return false;
  // 様 or 氏 followed by a kanji is part of a word (様子, 氏名, 様々), except in 様宛 and 様方.
  if ("様氏殿君".includes(honorific) && KANJI_CHAR.test(next) && !"宛方宅邸".includes(next)) return false;
  // Words that end in 様 without being a name: 技術仕様, 前回同様, 実施態様.
  if (honorific === "様" && "仕模同多異有斯態".includes(name[name.length - 1])) return false;
  return isNameWord(name);
}

function isLabeledName(name) {
  if (name.includes("・")) return isNameWord(name);
  const plain = name.replace(/ /g, "");
  return SURNAMES.some((s) => plain.startsWith(s)) && isNameWord(plain);
}

function isTightLabeledName(name) {
  if (!isLabeledName(name)) return false;
  const plain = name.replace(/ /g, "");
  const surname = SURNAMES.filter((s) => plain.startsWith(s)).sort((a, b) => b.length - a.length)[0];
  const next = plain[surname?.length ?? 0];
  return !surname || !next || !AFTER_SURNAME_NOT_NAME.includes(next);
}

function isNameWord(name) {
  const plain = name.replace(/ /g, "");
  return !NOT_NAMES.has(plain) && !NOT_NAME_ENDINGS.some((w) => plain.endsWith(w)) && !DEPARTMENT.test(plain);
}
