"""架空の個人情報を含む日本語・英語の業務文を作る。

出力は {"text": str, "spans": [[start, end, label], ...], "lang": "ja"|"en", "split": "train"|"eval"}。
ラベルは Privacy Filter の分類に合わせる（private_person など）。
会社名・公共の施設名は個人情報ではないので、ラベルを付けずに混ぜる。
"""
import json
import random
import string
import sys

SURNAMES = [("佐藤", "sato"), ("鈴木", "suzuki"), ("高橋", "takahashi"), ("田中", "tanaka"), ("伊藤", "ito"),
            ("渡辺", "watanabe"), ("山本", "yamamoto"), ("中村", "nakamura"), ("小林", "kobayashi"), ("加藤", "kato"),
            ("吉田", "yoshida"), ("山田", "yamada"), ("佐々木", "sasaki"), ("山口", "yamaguchi"), ("松本", "matsumoto"),
            ("井上", "inoue"), ("木村", "kimura"), ("林", "hayashi"), ("斎藤", "saito"), ("山崎", "yamazaki"),
            ("森", "mori"), ("池田", "ikeda"), ("橋本", "hashimoto"), ("阿部", "abe"), ("石川", "ishikawa"),
            ("山下", "yamashita"), ("中島", "nakajima"), ("石井", "ishii"), ("小川", "ogawa"), ("前田", "maeda"),
            ("岡田", "okada"), ("長谷川", "hasegawa"), ("藤田", "fujita"), ("後藤", "goto"), ("近藤", "kondo"),
            ("村上", "murakami"), ("遠藤", "endo"), ("青木", "aoki"), ("坂本", "sakamoto"), ("福田", "fukuda"),
            ("西村", "nishimura"), ("藤井", "fujii"), ("金子", "kaneko"), ("岡本", "okamoto"), ("藤原", "fujiwara"),
            ("中野", "nakano"), ("三浦", "miura"), ("原田", "harada"), ("松田", "matsuda"), ("竹内", "takeuchi"),
            ("上野", "ueno"), ("杉山", "sugiyama"), ("千葉", "chiba"), ("久保", "kubo"), ("野口", "noguchi")]
GIVEN = [("太郎", "taro"), ("花子", "hanako"), ("健一", "kenichi"), ("美咲", "misaki"), ("大輔", "daisuke"),
         ("陽子", "yoko"), ("翔太", "shota"), ("由美", "yumi"), ("誠", "makoto"), ("明美", "akemi"),
         ("拓也", "takuya"), ("恵", "megumi"), ("直樹", "naoki"), ("真由美", "mayumi"), ("和也", "kazuya"),
         ("智子", "tomoko"), ("浩二", "koji"), ("裕子", "yuko"), ("亮", "ryo"), ("彩", "aya"),
         ("隆", "takashi"), ("優子", "yuko"), ("健太", "kenta"), ("舞", "mai"), ("修", "osamu"),
         ("香織", "kaori"), ("剛", "tsuyoshi"), ("沙織", "saori"), ("聡", "satoshi"), ("典子", "noriko"),
         ("悠斗", "yuto"), ("葵", "aoi"), ("蓮", "ren"), ("結衣", "yui"), ("陽翔", "haruto"),
         ("凛", "rin"), ("大和", "yamato"), ("美羽", "miu"), ("湊", "minato"), ("芽依", "mei")]
KATAKANA_NAMES = [("ジョン・スミス", "john.smith"), ("マリア・ガルシア", "maria.garcia"), ("リー・ウェイ", "li.wei"),
                  ("アンナ・ミュラー", "anna.mueller"), ("グエン・ヴァン・アン", "nguyen.an"), ("デイビッド・ブラウン", "david.brown"),
                  ("ソフィア・ロッシ", "sofia.rossi"), ("キム・ミンジュン", "kim.minjun")]
EN_FIRST = ["James", "Mary", "Robert", "Patricia", "Michael", "Jennifer", "William", "Linda", "David", "Elizabeth",
            "Richard", "Barbara", "Joseph", "Susan", "Thomas", "Jessica", "Daniel", "Sarah", "Matthew", "Karen",
            "Emily", "Andrew", "Olivia", "Ethan", "Chloe", "Liam", "Priya", "Carlos", "Mei", "Hiroshi"]
EN_LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
           "Wilson", "Anderson", "Taylor", "Thomas", "Moore", "Jackson", "Martin", "Lee", "Thompson", "White",
           "Harris", "Clark", "Lewis", "Walker", "Hall", "Young", "Patel", "Nguyen", "Kowalski", "Okafor"]
PREF_CITY = [("東京都", "港区"), ("東京都", "千代田区"), ("東京都", "新宿区"), ("東京都", "世田谷区"), ("東京都", "江東区"),
             ("東京都", "葛飾区"), ("大阪府", "大阪市北区"), ("大阪府", "堺市堺区"), ("愛知県", "名古屋市中村区"), ("愛知県", "豊田市"),
             ("神奈川県", "横浜市西区"), ("神奈川県", "川崎市中原区"), ("埼玉県", "さいたま市大宮区"), ("千葉県", "千葉市美浜区"),
             ("福岡県", "福岡市博多区"), ("北海道", "札幌市中央区"), ("宮城県", "仙台市青葉区"), ("広島県", "広島市中区"),
             ("京都府", "京都市下京区"), ("兵庫県", "神戸市中央区"), ("静岡県", "浜松市中央区"), ("岐阜県", "大垣市")]
TOWNS = ["芝浦", "丸の内", "西新宿", "三軒茶屋", "豊洲", "梅田", "中之島", "名駅", "栄", "みなとみらい", "小杉町", "桜木町",
         "幕張", "博多駅前", "大通西", "一番町", "紙屋町", "本町", "緑町", "旭町", "中央", "若葉台", "亀有", "金町"]
BUILDINGS = ["サンライズ", "グリーンヒルズ", "パークサイド", "メゾン桜", "ライオンズ", "シティタワー", "第一", "コーポ緑"]
EN_STREETS = ["Maple Street", "Oak Avenue", "Pine Road", "Cedar Lane", "Elm Drive", "Lakeview Blvd", "Hillcrest Way",
              "Sunset Avenue", "River Road", "Park Place"]
EN_CITIES = [("Springfield", "IL", "62704"), ("Austin", "TX", "78701"), ("Portland", "OR", "97205"), ("Denver", "CO", "80202"),
             ("Boston", "MA", "02108"), ("Seattle", "WA", "98101"), ("Madison", "WI", "53703"), ("Raleigh", "NC", "27601")]
DOMAINS_JA = ["example.co.jp", "sample-shoji.co.jp", "mail.example.jp", "test-kogyo.com", "demo-bank.jp",
              "kaisha.example.ne.jp", "univ.example.ac.jp"]
DOMAINS_EN = ["example.com", "mail.example.org", "acme-corp.example", "contoso.example", "fabrikam.example.net"]
ORGS_JA = ["株式会社サンプル商事", "東西工業株式会社", "みらい銀行", "青葉システムズ", "北斗物産", "株式会社テスト電機",
           "ひかり保険", "さくら物流", "中央区役所", "日本特許庁"]
ORGS_EN = ["Acme Corporation", "Globex Ltd.", "Initech", "Contoso Bank", "Northwind Traders", "the city council"]
BANKS_JA = [("みらい", "本店"), ("さくら", "新宿"), ("あおば", "梅田"), ("ひかり", "名古屋"), ("東西", "横浜")]

FW = str.maketrans("0123456789-", "０１２３４５６７８９－")


class Builder:
    """文字列を組み立てながら、ラベル付きの区間を記録する。"""

    def __init__(self):
        self.parts, self.spans, self.pos = [], [], 0

    def lit(self, s):
        self.parts.append(s)
        self.pos += len(s)

    def ent(self, s, label):
        self.spans.append([self.pos, self.pos + len(s), label])
        self.lit(s)

    def done(self):
        return "".join(self.parts), self.spans


def digits(r, n):
    return "".join(r.choice(string.digits) for _ in range(n))


def ja_person(r, full_ratio=0.6):
    s, sr = r.choice(SURNAMES)
    g, gr = r.choice(GIVEN)
    if r.random() < 0.08:
        k, kr = r.choice(KATAKANA_NAMES)
        return k, k.split("・")[0], kr
    sep = r.choice(["", "", " ", "　"])
    if r.random() < full_ratio:
        return f"{s}{sep}{g}", s, f"{gr}.{sr}"
    return s, s, f"{sr}{r.randint(1, 99)}"


def en_person(r):
    f, l = r.choice(EN_FIRST), r.choice(EN_LAST)
    style = r.random()
    if style < 0.6:
        return f"{f} {l}", f"{f.lower()}.{l.lower()}"
    if style < 0.8:
        return f"{f[0]}. {l}", f"{f[0].lower()}{l.lower()}"
    return f"{f} {r.choice(string.ascii_uppercase)}. {l}", f"{f.lower()}{l.lower()}{r.randint(1, 99)}"


def ja_address(r):
    pref, city = r.choice(PREF_CITY)
    town = r.choice(TOWNS)
    a, b, c = r.randint(1, 9), r.randint(1, 30), r.randint(1, 20)
    style = r.random()
    if style < 0.4:
        body = f"{pref}{city}{town}{a}丁目{b}番{c}号"
    elif style < 0.8:
        body = f"{pref}{city}{town}{a}-{b}-{c}"
    else:
        body = f"{city}{town}{a}-{b}-{c}".translate(FW) if r.random() < 0.5 else f"{city}{town}{a}-{b}-{c}"
    if r.random() < 0.35:
        body += f" {r.choice(BUILDINGS)}{r.choice(['ビル', 'マンション', 'ハイツ'])}{r.randint(2, 12)}0{r.randint(1, 9)}号室"
    if r.random() < 0.3:
        body = f"〒{digits(r, 3)}-{digits(r, 4)} " + body
    return body


def en_address(r):
    city, st, z = r.choice(EN_CITIES)
    body = f"{r.randint(10, 9999)} {r.choice(EN_STREETS)}"
    if r.random() < 0.3:
        body += f", Apt {r.randint(1, 40)}{r.choice('ABCD')}"
    return f"{body}, {city}, {st} {z}"


def ja_phone(r):
    style = r.random()
    if style < 0.35:
        p = f"0{r.choice(['90', '80', '70'])}-{digits(r, 4)}-{digits(r, 4)}"
    elif style < 0.65:
        p = r.choice([f"03-{digits(r, 4)}-{digits(r, 4)}", f"06-{digits(r, 4)}-{digits(r, 4)}",
                      f"052-{digits(r, 3)}-{digits(r, 4)}", f"045-{digits(r, 3)}-{digits(r, 4)}"])
    elif style < 0.75:
        p = f"(03) {digits(r, 4)}-{digits(r, 4)}"
    elif style < 0.85:
        p = f"+81-90-{digits(r, 4)}-{digits(r, 4)}"
    elif style < 0.93:
        p = f"0{r.choice(['90', '80'])}{digits(r, 8)}"
    else:
        p = f"0{r.choice(['90', '80'])}-{digits(r, 4)}-{digits(r, 4)}".translate(FW)
    return p


def en_phone(r):
    style = r.random()
    if style < 0.5:
        return f"({digits(r, 3)}) {digits(r, 3)}-{digits(r, 4)}"
    if style < 0.8:
        return f"{digits(r, 3)}-{digits(r, 3)}-{digits(r, 4)}"
    return f"+1 {digits(r, 3)} {digits(r, 3)} {digits(r, 4)}"


def email(r, local, domains):
    return f"{local}@{r.choice(domains)}"


def ja_date(r):
    y, m, d = r.randint(1950, 2005), r.randint(1, 12), r.randint(1, 28)
    style = r.random()
    if style < 0.45:
        return f"{y}年{m}月{d}日"
    if style < 0.65:
        if y >= 1989:
            return f"平成{y - 1988}年{m}月{d}日"
        return f"昭和{y - 1925}年{m}月{d}日"
    if style < 0.85:
        return f"{y}/{m:02d}/{d:02d}"
    return f"{y}-{m:02d}-{d:02d}"


def en_date(r):
    y, m, d = r.randint(1950, 2005), r.randint(1, 12), r.randint(1, 28)
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
    style = r.random()
    if style < 0.5:
        return f"{months[m - 1]} {d}, {y}"
    if style < 0.8:
        return f"{m:02d}/{d:02d}/{y}"
    return f"{y}-{m:02d}-{d:02d}"


def account(r):
    return digits(r, 7)


def card(r):
    return f"4{digits(r, 3)}-{digits(r, 4)}-{digits(r, 4)}-{digits(r, 4)}"


def secret(r):
    style = r.random()
    alnum = string.ascii_letters + string.digits
    if style < 0.3:
        return "sk-" + "".join(r.choice(alnum) for _ in range(32))
    if style < 0.5:
        return "ghp_" + "".join(r.choice(alnum) for _ in range(36))
    if style < 0.65:
        return "AKIA" + "".join(r.choice(string.ascii_uppercase + string.digits) for _ in range(16))
    return "".join(r.choice(alnum + "#$%&!") for _ in range(r.randint(8, 14)))


def url(r, handle, en=False):
    if en:
        return r.choice([f"https://www.linkedin.example.com/in/{handle.replace('.', '-')}",
                         f"https://github.example.com/{handle.replace('.', '')}",
                         f"https://{handle.replace('.', '')}.blog.example.com/"])
    return r.choice([f"https://www.example.co.jp/staff/{handle.replace('.', '-')}",
                     f"https://sns.example.jp/@{handle.replace('.', '_')}",
                     f"https://{handle.replace('.', '')}.example-blog.jp/"])


# テンプレート: 波括弧の中が差し込み口。
#   P=人名(フル/姓)  Ps=姓のみ  A=住所  T=電話  E=メール  D=生年月日など  AC=口座番号  CD=カード番号
#   S=秘密情報  U=個人のURL  O=組織名（ラベルなし）  B=銀行名と支店（ラベルなし）
JA_TRAIN = [
    "{O}営業部の{P}です。お問い合わせは{T}までお願いします。",
    "{Ps}部長、来週の打ち合わせ資料を共有します。ご確認ください。",
    "担当：{P}（{E}）",
    "お届け先：{A}　{P}様　電話：{T}",
    "{P}さんの生年月日は{D}です。",
    "振込先は{B}普通{AC}です。名義は{P}になります。",
    "ログイン用の初期パスワードは「{S}」です。初回ログイン後に変更してください。",
    "本件は{Ps}課長が対応します。詳細は{E}へご連絡ください。",
    "出席者：{P}、{P}、{P}（以上{O}）",
    "{P}様のご住所を{A}に変更しました。",
    "緊急連絡先：{P}（携帯 {T}）",
    "APIキー {S} を環境変数に設定してから実行してください。",
    "{Ps}さんは{D}生まれだと伺っています。",
    "{P}さんのプロフィールは{U}にあります。",
    "クレジットカード番号 {CD} の有効期限が近づいています。",
    "本日の会議は{O}本社の第3会議室で行います。",
    "{P}（{O}）より、見積書をお送りいたします。",
    "請求書の送付先は{A}、宛名は{P}様でお願いします。",
    "新しく配属された{P}さんを紹介します。連絡先は{T}です。",
    "{Ps}先生への連絡は{E}にお願いします。",
    "面接予定者：{P}（{D}生）、現住所 {A}",
    "{O}の{Ps}様から、{T}にお電話がありました。折り返しをお願いします。",
    "アクセストークン：{S}",
    "退職者 {P} のアカウントを停止してください。メールアドレスは{E}です。",
    "口座番号{AC}への入金を確認しました。",
    "{P}様、いつもお世話になっております。{O}の{Ps}です。",
    "社内システムの管理者は{P}さんです。不具合は{E}まで。",
    "顧客情報：氏名 {P}／電話 {T}／住所 {A}",
    "{Ps}主任が{O}との契約書を確認しています。",
    "本人確認のため、生年月日（{D}）と電話番号（{T}）を伺いました。",
    "先日の展示会では{O}のブースに多くの来場者がありました。",
    "研修の講師は{P}さんにお願いしています。",
    "{P}さんのブログ（{U}）で製品が紹介されていました。",
    "テスト環境のDBパスワードは{S}に更新済みです。",
    "宛先：{E}、CC：{E}",
    "{Ps}社長と{Ps}専務が来週ご来社されます。",
    "この件は{O}の窓口ではなく、{P}さん（{T}）に直接ご相談ください。",
    "{P}は{D}付けで入社しました。",
    "配送先を{A}から{A}へ変更したいとのご連絡がありました。",
    "カード番号{CD}、名義人{P}で決済が失敗しました。",
    "議事録作成：{P}　確認：{P}",
    "{Ps}さん、明日の出張の新幹線は東京駅9時発です。",
    "{O}の株主総会は来月開催されます。",
    "SSHの秘密鍵のパスフレーズは{S}です。",
    "以下の方に資料を送付しました：{P}（{E}）、{P}（{E}）",
    "{P}さんの自宅（{A}）に書類を郵送します。",
    "電話番号が{T}から{T}に変わりました。",
    "担当者変更のお知らせ：{P}から{P}に変更となります。",
    "{B}の口座（普通 {AC}）を給与振込先として登録しました。",
    "特許出願の手続きは{O}を通じて行います。",
]
JA_EVAL = [
    "恐れ入りますが、{Ps}様のご連絡先（{T}）をご確認ください。",
    "【重要】{P}さんのパスワード「{S}」が漏えいした可能性があります。",
    "{A}在住の{P}さん（{D}生まれ）から問い合わせがありました。",
    "見積の件、{Ps}係長より{E}宛てに返信済みです。",
    "{O}の担当は{P}さんで、直通は{T}とのことです。",
    "支払いは{B}普通預金{AC}へお願いいたします。",
    "{P}さんの個人ページ：{U}",
    "会員情報の更新：{P}様、新住所 {A}、新電話番号 {T}",
    "{Ps}君、例のAPIトークン（{S}）は使わないでください。",
    "来週の勉強会は{O}の大会議室で開きます。参加は自由です。",
    "申込者：{P}　生年月日：{D}　連絡先：{E}",
    "{P}様のカード（{CD}）は本日停止しました。",
    "{Ps}さんと{Ps}さんが、{A}の現場を確認しに行きます。",
    "株主総会の議長は{O}の代表取締役が務めます。",
    "お客様（{P}様、{T}）より返品のご依頼がありました。",
    "新任の{P}さんは、メールが{E}、携帯が{T}です。",
    "{P}さんが{D}に提出した書類を確認してください。",
    "{O}向けの提案書は、{Ps}部長の承認待ちです。",
    "秘密鍵 {S} はリポジトリから削除してください。",
    "{P}さん（{A}）宛ての荷物が返送されました。",
]
EN_TRAIN = [
    "Please contact {P} at {E} or call {T}.",
    "Ship to: {P}, {A}.",
    "{P}'s date of birth is {D}.",
    "Wire the payment to account {AC} at {O}.",
    "The API key is {S}; do not share it with anyone.",
    "Meeting notes ({O}): attendees were {P} and {P}.",
    "Her public profile is at {U}.",
    "The card {CD} was declined for {P}.",
    "{P} moved from {A} to {A} last year.",
    "Reset the password to {S} and notify {E}.",
    "Our quarterly review with {O} is scheduled for next Tuesday.",
    "Emergency contact: {P}, phone {T}.",
    "Hi {P}, thanks for the update. I'll forward it to {P}.",
    "Customer {P} (DOB {D}) called from {T} about a refund.",
    "Send the signed contract to {P} at {A}.",
    "The deploy token {S} expires tonight.",
    "{P} joined {O} on {D}.",
    "Invoices go to {E}; questions go to {P}.",
    "{P} wrote about the launch on {U}.",
    "The conference was held at the convention center downtown.",
    "Account holder {P}, account number {AC}.",
    "Please update the record for {P}: phone {T}, email {E}.",
    "Mr. {Ps} approved the budget yesterday.",
    "Dr. {Ps} will review the results with {P}.",
    "{O} announced a new product line this morning.",
]
EN_EVAL = [
    "Could you ask {P} to call me back at {T}?",
    "Our records show {P} lives at {A}.",
    "Login for the staging server: admin / {S}",
    "Refund issued to card {CD} for {P}.",
    "Ms. {Ps} can be reached at {E}.",
    "{P}, born {D}, applied for the analyst role.",
    "The workshop will take place at {O} headquarters.",
    "Find {P} online at {U}.",
    "Transfer to account {AC} was completed for {P}.",
    "Note from {P}: please cc {E} on all replies.",
]
MIXED = [
    "担当は{EP}さん（{E}）です。",
    "{EP}さんから英語の契約書が届きました。連絡先は{T}です。",
    "Please send the files to {P}さん at {E}.",
]


def render(r, template, lang):
    b = Builder()
    i = 0
    persons = []
    while i < len(template):
        if template[i] == "{":
            j = template.index("}", i)
            key = template[i + 1:j]
            i = j + 1
            if key == "P":
                if lang == "ja":
                    name, sur, local = ja_person(r)
                else:
                    name, local = en_person(r)
                persons.append(local)
                b.ent(name, "private_person")
            elif key == "EP":
                name, local = en_person(r)
                persons.append(local)
                b.ent(name, "private_person")
            elif key == "Ps":
                if lang == "ja":
                    s, sr = r.choice(SURNAMES)
                    persons.append(sr)
                    b.ent(s, "private_person")
                else:
                    l = r.choice(EN_LAST)
                    persons.append(l.lower())
                    b.ent(l, "private_person")
            elif key == "A":
                b.ent(ja_address(r) if lang == "ja" else en_address(r), "private_address")
            elif key == "T":
                b.ent(ja_phone(r) if lang == "ja" else en_phone(r), "private_phone")
            elif key == "E":
                local = persons[-1] if persons and r.random() < 0.7 else (
                    ja_person(r)[2] if lang == "ja" else en_person(r)[1])
                b.ent(email(r, local, DOMAINS_JA if lang == "ja" else DOMAINS_EN), "private_email")
            elif key == "D":
                b.ent(ja_date(r) if lang == "ja" else en_date(r), "private_date")
            elif key == "AC":
                b.ent(account(r), "account_number")
            elif key == "CD":
                b.ent(card(r), "account_number")
            elif key == "S":
                b.ent(secret(r), "secret")
            elif key == "U":
                handle = persons[-1] if persons else (ja_person(r)[2] if lang == "ja" else en_person(r)[1])
                b.ent(url(r, handle, en=(lang != "ja")), "private_url")
            elif key == "O":
                b.lit(r.choice(ORGS_JA if lang == "ja" else ORGS_EN))
            elif key == "B":
                bank, branch = r.choice(BANKS_JA)
                b.lit(f"{bank}銀行{branch}支店")
            else:
                raise KeyError(key)
        else:
            b.lit(template[i])
            i += 1
    return b.done()


def make(r, templates, lang, split, n, k_range=(1, 3)):
    out = []
    for _ in range(n):
        k = r.randint(*k_range)
        texts, spans, off = [], [], 0
        for t in r.sample(templates, k):
            text, sp = render(r, t, lang)
            if texts:
                sep = "" if lang == "ja" else " "
                if r.random() < 0.3:
                    sep = "\n"
                texts.append(sep)
                off += len(sep)
            spans += [[s + off, e + off, lab] for s, e, lab in sp]
            texts.append(text)
            off += len(text)
        out.append({"text": "".join(texts), "spans": spans, "lang": lang, "split": split})
    return out


def main(path, seed=0):
    r = random.Random(seed)
    data = []
    data += make(r, JA_TRAIN, "ja", "train", 2400)
    data += make(r, MIXED + JA_TRAIN[:10], "ja", "train", 200)
    data += make(r, EN_TRAIN, "en", "train", 1200)
    data += make(r, JA_EVAL, "ja", "eval", 400)
    data += make(r, EN_EVAL, "en", "eval", 200)
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    print(len(data), "examples")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/synth.json")
