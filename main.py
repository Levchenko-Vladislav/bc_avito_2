import csv
import json
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

# 1. Загрузка данных
train = pd.read_csv('train.csv', dtype={'chat_id': str})
val = pd.read_csv('val.csv', dtype={'chat_id': str})
test = pd.read_csv('test.csv', dtype={'chat_id': str})

UNIT_PATTERN = (
    r'(?:'
    r'тыс\.?\s*руб(?:лей|\.|)|т\.?\s*р\.?|тр|тыс\.?|тысяч[иу]?|тыщ[иу]?|'
    r'млн\.?|миллион(?:ов|а|)?|лям(?:а|ов)?|лимон(?:а|ов)?|'
    r'руб(?:лей|\.|)|₽|р\.?|к|k|usd|\$|€|доллар(?:ов|а)?'
    r')'
)

NUM_PATTERN = (
    r'\d{1,3}(?:[ \t\u00a0.,]\d{3})+(?:[.,]\d+)?'
    r'|\d+(?:[.,]\d+)?'
)

PRICE_REGEX = re.compile(
    rf'(?<![\w.,/+-])({NUM_PATTERN}(?:[ \t\u00a0]*{UNIT_PATTERN})?)(?![\w])',
    flags=re.IGNORECASE
)

WORD_PRICES = {
    'миллион': 1_000_000, 'милион': 1_000_000, 'лям': 1_000_000, 'лимон': 1_000_000,
    'два миллиона': 2_000_000, 'миллион сто': 1_100_000, 'миллион двести': 1_200_000,
    'миллион тридцать': 1_030_000, 'миллион пятьдесят': 1_050_000,
    'пятьсот тысяч рублей': 500_000, 'пятьсот тысяч': 500_000,
    'триста сорок тысяч': 340_000,
    'полтинник': 50_000, 'сотку': 100, 'десятку': 10_000,
    'тысячу рублей': 1_000, 'тысячу': 1_000, 'тысяча': 1_000, 'тыщу': 1_000,
    'одну тысячу рублей': 1_000, 'пять тысяч': 5_000, 'тысячи две': 2_000,
    'пятёрку': 5_000, 'пятерку': 5_000,
}
WORD_REGEX = re.compile(
    r'(?<![а-яё])(' + '|'.join(sorted(map(re.escape, WORD_PRICES.keys()), key=len, reverse=True)) + r')(?![а-яё])',
    flags=re.IGNORECASE
)

OFFER_CUE_BEFORE = re.compile(
    r'(?:^|[\s,(])(?:за|до|максимум|макс|предложу|предложить|готов(?:а|ы)?\s+(?:забрать\s+|взять\s+|отдать\s+|дать\s+|предложить\s+)?|'
    r'заберу|возьму|дам|бюджет|рассчитываю\s+на|устроит|потолок|предел|край|не\s+больше|не\s+выше|в\s+районе|около|по)\s*$',
    flags=re.IGNORECASE
)
OFFER_CUE_AFTER = re.compile(
    r'^\s*(?:отдадите|отдашь|продадите|продашь|сдадите|договоримся|уступите|реально|возможно|интересно|пойдет|пойдёт|'
    r'устроит|заберу|возьму|готов|максимум|предел|край|потолок|наличными|налом|сразу|сегодня|завтра|\?|\))',
    flags=re.IGNORECASE
)
NON_PRICE_AFTER = re.compile(
    r'^\s*(?:г\.?|год[ау]?|лет|мес(?:яцев|\.)?|дн(?:ей|я)|час(?:ов|а)?|мин(?:ут)?|'
    r'км|тыс\.?\s*км|пробег|л\.?\s*с|объем|объём|м2|м²|кв\.?\s*м|соток|сотки|этаж|комнат|'
    r'гб|gb|тб|tb|мб|гц|hz|дюйм|см|мм|кг|гр|шт|палет|рулон|человек|чел|%|процент)',
    flags=re.IGNORECASE
)
DISCOUNT_BEFORE = re.compile(
    r'(?:скидк[ауеи]|скиньте|скинете|уступите|уступить|дешевле\s+на|минус|доплат[ауеы]|доставк[ауеи])\s*$',
    flags=re.IGNORECASE
)
BUDGET_RANGE_CUE = re.compile(
    r'(?:бюджет\s+на\s+услугу\s+до|бюджет\s+до|в\s+пределах|в\s+районе|ближе\s+к|не\s+более|не\s+дороже)\s*$',
    flags=re.IGNORECASE
)
IS_RANGE_UPPER = re.compile(r'[-–—]\s*$')

def parse_numeric_value(span: str) -> float:
    s = span.lower().strip()
    if s in WORD_PRICES:
        return float(WORD_PRICES[s])

    mult = 1.0
    if re.search(r'(?:млн|миллион|милион|лям|лимон)', s):
        mult = 1_000_000.0
    elif re.search(r'(?:тыс|тысяч|тыщ|т\.?\s*р|тр|(?<!\w)т\.?$|(?<!\w)[кk]$)', s):
        mult = 1_000.0

    num_m = re.search(NUM_PATTERN, s)
    if not num_m:
        return 0.0

    raw_num = re.sub(r'[ \t\u00a0]+', '', num_m.group(0))

    try:
        if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', raw_num):
            val = float(re.sub(r'[.,]', '', raw_num))
        else:
            val = float(raw_num.replace(',', '.'))
    except ValueError:
        return 0.0

    return val * mult

def extract_candidates(payload_str: str, vertical: str):
    msgs = json.loads(payload_str)
    buyer_msgs = [(i, m['text']) for i, m in enumerate(msgs) if not m['side'] and m.get('text')]
    seller_texts = [m['text'] for m in msgs if m['side'] and m.get('text')]

    seller_vals = []
    for st in seller_texts:
        for m in PRICE_REGEX.finditer(st):
            v = parse_numeric_value(m.group(1))
            if v > 0:
                seller_vals.append(v)
    seller_med = float(np.median(seller_vals)) if seller_vals else -1.0

    candidates = []
    n_buyer = len(buyer_msgs)
    for b_idx, (msg_idx, text) in enumerate(buyer_msgs):
        matches = list(PRICE_REGEX.finditer(text)) + list(WORD_REGEX.finditer(text))
        for m in matches:
            span = m.group(1).strip(' \t\r\n?')
            if not span:
                continue
            start, end = m.span(1)
            before = text[max(0, start - 35):start]
            after = text[end:min(len(text), end + 35)]

            num_val = parse_numeric_value(span)
            if num_val <= 0:
                continue

            norm_val = num_val
            if seller_med > 0 and num_val < 10_000 and seller_med >= 50_000 and num_val * 1000 <= seller_med * 1.5:
                norm_val = num_val * 1000.0

            has_unit = int(bool(re.search(UNIT_PATTERN, span, flags=re.IGNORECASE)))
            cue_before = int(bool(OFFER_CUE_BEFORE.search(before)))
            cue_after = int(bool(OFFER_CUE_AFTER.search(after)))
            non_price = int(bool(NON_PRICE_AFTER.search(after)))
            is_discount = int(bool(DISCOUNT_BEFORE.search(before)))
            is_year = int(1990 <= num_val <= 2027 and not has_unit and not cue_before)
            is_only_span = int(text.strip(' ?.!)') == span)
            has_qmark = int('?' in text[end:end+5])

            ratio_to_seller = (norm_val / seller_med) if seller_med > 0 else -1.0
            in_reasonable_range = int(0.3 <= ratio_to_seller <= 1.25) if seller_med > 0 else 0

            feats = {
                'vertical': vertical,
                'num_val_log': np.log1p(num_val),
                'norm_val_log': np.log1p(norm_val),
                'has_unit': has_unit,
                'cue_before': cue_before,
                'cue_after': cue_after,
                'non_price': non_price,
                'is_discount': is_discount,
                'is_year': is_year,
                'is_only_span': is_only_span,
                'has_qmark': has_qmark,
                'b_pos_rel': b_idx / max(1, n_buyer),
                'is_first_buyer_msg': int(b_idx == 0),
                'is_last_buyer_msg': int(b_idx == n_buyer - 1),
                'n_buyer_msgs': n_buyer,
                'msg_len': len(text),
                'span_len': len(span),
                'seller_med_log': np.log1p(seller_med) if seller_med > 0 else -1.0,
                'ratio_to_seller': ratio_to_seller,
                'in_reasonable_range': in_reasonable_range,
                'has_space_or_sep': int(bool(re.search(r'[\s.,]', span))),
                'is_budget_range_cue': int(bool(BUDGET_RANGE_CUE.search(before))),
                'is_range_second_num': int(bool(IS_RANGE_UPPER.search(before))),
                'in_services': int(vertical == 'Services'),
                'in_realty': int(vertical == 'Realty'),
            }
            candidates.append({
                'span': span,
                'norm_val': norm_val,
                'b_idx': b_idx,
                'feats': feats
            })
    return candidates

def build_dataset(df, is_train=True):
    rows = []
    for idx, row in df.iterrows():
        cands = extract_candidates(row['payload'], row['vertical'])
        target = row['target'] if is_train else None
        for c in cands:
            rec = dict(c['feats'])
            rec['chat_id'] = row['chat_id']
            rec['span'] = c['span']
            rec['norm_val'] = c['norm_val']
            rec['b_idx'] = c['b_idx']
            if is_train:
                rec['label'] = int(c['span'] == target)
            rows.append(rec)
    return pd.DataFrame(rows)

train_cands = build_dataset(train, is_train=True)
val_cands = build_dataset(val, is_train=True)
test_cands = build_dataset(test, is_train=False)

FEATURE_COLS = [
    'num_val_log', 'norm_val_log', 'has_unit', 'cue_before', 'cue_after',
    'non_price', 'is_discount', 'is_year', 'is_only_span', 'has_qmark',
    'b_pos_rel', 'is_first_buyer_msg', 'is_last_buyer_msg', 'n_buyer_msgs',
    'msg_len', 'span_len', 'seller_med_log', 'ratio_to_seller',
    'in_reasonable_range', 'has_space_or_sep',
    'v_Goods', 'v_Transport', 'v_Realty', 'v_Services',
    'cand_count_in_chat', 'is_max_norm_val_in_chat', 'rank_norm_val_desc'
]

def add_group_features(df_c):
    for v in ['Goods', 'Transport', 'Realty', 'Services']:
        df_c[f'v_{v}'] = (df_c['vertical'] == v).astype(int)
    grp = df_c.groupby('chat_id')['norm_val']
    df_c['cand_count_in_chat'] = grp.transform('count')
    df_c['max_val'] = grp.transform('max')
    df_c['is_max_norm_val_in_chat'] = (df_c['norm_val'] == df_c['max_val']).astype(int)
    df_c['rank_norm_val_desc'] = grp.rank(ascending=False, method='min')
    return df_c

train_cands = add_group_features(train_cands)
val_cands = add_group_features(val_cands)
test_cands = add_group_features(test_cands)

clf = HistGradientBoostingClassifier(
    max_iter=350,
    learning_rate=0.05,
    max_depth=6,
    min_samples_leaf=25,
    random_state=42
)
clf.fit(train_cands[FEATURE_COLS], train_cands['label'])

def predict_for_df(base_df, cands_df, thresholds_by_vert):
    cands_df = cands_df.copy()
    cands_df['prob'] = clf.predict_proba(cands_df[FEATURE_COLS])[:, 1]
    cands_df['thr'] = cands_df['vertical'].map(thresholds_by_vert)
    passed = cands_df[cands_df['prob'] >= cands_df['thr']].copy()

    passed.sort_values(
        by=['chat_id', 'norm_val', 'b_idx', 'prob'],
        ascending=[True, False, False, False],
        inplace=True
    )
    best = passed.drop_duplicates('chat_id').set_index('chat_id')['span'].to_dict()
    return [best.get(cid, 'NONE') for cid in base_df['chat_id']]

def eval_macro_f1(df_true, preds):
    df_eval = df_true[['vertical', 'target']].copy()
    df_eval['pred'] = preds
    f1s = {}
    for v, g in df_eval.groupby('vertical'):
        P = (g['pred'] != 'NONE').sum()
        T = (g['target'] != 'NONE').sum()
        C = ((g['pred'] != 'NONE') & (g['pred'] == g['target'])).sum()
        f1s[v] = (2 * C / (P + T)) if (P + T) > 0 else 0.0
    return np.mean(list(f1s.values())), f1s

best_thresholds = {}
for v in ['Goods', 'Transport', 'Realty', 'Services']:
    sub_val = val[val['vertical'] == v].reset_index(drop=True)
    sub_cands = val_cands[val_cands['vertical'] == v].copy()
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.20, 0.75, 56):
        preds_v = predict_for_df(sub_val, sub_cands, {v: t})
        score_v, _ = eval_macro_f1(sub_val, preds_v)
        if score_v > best_score:
            best_score = score_v
            best_t = float(t)
    best_thresholds[v] = best_t

val_preds = predict_for_df(val, val_cands, best_thresholds)
macro_f1, vert_f1 = eval_macro_f1(val, val_preds)
print("Best thresholds:", best_thresholds)
print(f"Val Macro-F1: {macro_f1:.4f} | Per vertical: {vert_f1}")

full_cands = pd.concat([train_cands, val_cands], ignore_index=True)
clf.fit(full_cands[FEATURE_COLS], full_cands['label'])

test_preds = predict_for_df(test, test_cands, best_thresholds)
sub = pd.DataFrame({
    'chat_id': test['chat_id'].astype(str),
    'target_price': test_preds
})

sub['target_price'] = sub['target_price'].apply(
    lambda x: 'NONE' if not x or not str(x).strip() else re.sub(r'[\r\n\x00-\x1f]', '', str(x)).strip()
)

sub.to_csv('answer.csv', index=False, encoding='utf-8', quoting=csv.QUOTE_MINIMAL)
print("Saved answer.csv:", sub.shape)
print(sub.head(15))
