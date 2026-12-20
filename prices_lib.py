"""Общий код решений: загрузка данных, кандидаты, 48 признаков, метрика, LightGBM, answer.csv.

Используется ноутбуками rumodernbert_frozen.ipynb и rumodernbert_finetune.ipynb
(логика та же, что в lgbm_baseline.ipynb).
"""
import json
import math
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

VERTICALS = ['Goods', 'Realty', 'Services', 'Transport']
VERTICAL_RU = {'Goods': 'Товары', 'Realty': 'Недвижимость', 'Services': 'Услуги', 'Transport': 'Транспорт'}
N_FOLDS = 5
SEEDS = [0, 1, 2, 3, 4]
NUM_BOOST_ROUND = 400
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.025)
LGB_PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  deterministic=True, force_row_wise=True, verbose=-1)


# ---------------------------------------------------------------- данные
def load_data(data_dir):
    """train (без повторяющихся chat_id), val, test; все колонки — строки."""
    data_dir = Path(data_dir)
    read = lambda name: pd.read_csv(data_dir / name, dtype=str, keep_default_na=False)
    train_raw, val, test = read('train.csv'), read('val.csv'), read('test.csv')
    dup_ids = train_raw.loc[train_raw.chat_id.duplicated(keep=False), 'chat_id'].unique()
    train = train_raw[~train_raw.chat_id.isin(dup_ids)].reset_index(drop=True)
    return train, val, test


# ---------------------------------------------------------------- кандидаты
MASK_RE = re.compile(r'\\u[0-9A-Fa-f]{4}|<[A-Z_]+(?:-#\d+)?>')
ESCAPE_RE = re.compile(r'\\u[0-9A-Fa-f]{4}')


def mask(text):
    """Заменяет эскейпы \\uXXXX и плейсхолдеры <...-#N> на \\x00 той же длины."""
    return MASK_RE.sub(lambda m: '\x00' * len(m.group(0)), text)


UNIT = (r'(?:тысяч[иау]?|тыщ[иа]?|тыс\.?|т\.?\s?р\.?|тр|т|к|k|К|K'
        r'|миллион[аов]*|млн\.?|мил|лям[аов]?|рублей|рубля|руб\.?|р\.?|₽)')
NUM = r'\d+(?:[.,]\d+)*(?:[ \xa0]\d{3}(?!\d))*'
CAND_RE = re.compile(r'(?<!\d)(' + NUM + r')((?:[ \xa0]?' + UNIT + r'(?![а-яёА-ЯЁa-zA-Z]))*)')
THOUSAND_RE = re.compile(r'тыс|тыщ|^т|т\.?\s?р|тр|^к|^k', re.I)
MILLION_RE = re.compile(r'млн|милл|мил|лям', re.I)


def parse_value(num, unit):
    s = num.replace('\xa0', ' ')
    if re.fullmatch(r'\d{1,3}( \d{3})+', s):
        value = float(s.replace(' ', ''))
    else:
        s = s.replace(' ', '')
        if re.fullmatch(r'\d{1,3}([.,]\d{3}){2,}', s):
            value = float(re.sub('[.,]', '', s))
        elif re.fullmatch(r'\d+[.,]\d+', s):
            a, b = re.split('[.,]', s)
            value = float(a + b) if (len(b) == 3 and not unit.strip()) else float(a + '.' + b)
        else:
            digits = re.sub(r'[^0-9]', '', s)
            value = float(digits) if digits else 0.0
    unit = unit.strip()
    if MILLION_RE.search(unit):
        value *= 1e6
    elif unit and THOUSAND_RE.search(unit):
        value *= 1e3
    return value


def find_numbers(text):
    return [(m, parse_value(m.group(1), m.group(2))) for m in CAND_RE.finditer(mask(text))]


def span_variants(text, m):
    """(тип, строка): 0 — только число, 1 — с единицами, 2 — без точки в конце."""
    core = text[m.start(1):m.end(1)]
    full = text[m.start():m.end()].rstrip()
    variants = []
    for kind, s in ((0, core), (1, full), (2, full.rstrip('.').rstrip())):
        if s and s not in [v for _, v in variants]:
            variants.append((kind, s))
    return variants


def buyer_occurrences(msgs):
    """Вхождения чисел у покупателя в фиксированном порядке: [(индекс сообщения, номер среди покупательских, match, значение)].
    Порядковый номер в этом списке — occ_k, общий ключ для признаков и для BERT."""
    out = []
    buyer_idx = [i for i, m in enumerate(msgs) if not m['side']]
    for bi, i in enumerate(buyer_idx):
        for m, v in find_numbers(msgs[i]['text']):
            out.append((i, bi, m, v))
    return out


# ---------------------------------------------------------------- 48 признаков
POS_WORDS = re.compile(r'за\b|отда|забер|возьм|куп|могу|предлаг|готов|бюджет|максим|макс|край|торг|уступ'
                       r'|договор|скин|устро|потян|рассмотр|налич|на руках|деньг|предлож|сдад|сним'
                       r'|отдаш|продад|продаш')
NEG_LEFT = re.compile(r'доставк|скидк|доплат|обмен|пробег|этаж|размер|номер|год|лет|время|адрес|площад|разниц')
RIGHT_FLAGS = {name: re.compile(p) for name, p in {
    'km': r'^\s*(тыс\.?\s*)?км',
    'year': r'^\s*(г\.|год|гг)',
    'qty': r'^\s*(шт|штук|раз|чел|человек|пар|комплект)',
    'time': r'^\s*(:\d\d|час|ч\b|мин|утра|вечера)',
    'area': r'^\s*(м2|м²|кв|сот|га\b)',
    'pct': r'^\s*%',
    'month': r'^\s*(/?\s*мес|в мес|в месяц|сут|в сутки|ноч)',
    'size': r'^\s*(см|мм|кг|л\b|литр|гб|gb|дюйм|"|w|вт)',
    'range': r'^\s*[-–]\s*\d',
    'q': r'^[^\n]{0,6}\?',
}.items()}
VERTICAL_CODE = {v: i for i, v in enumerate(VERTICALS)}
META_COLS = ['chat_id', 'vertical', 'target', 'text', 'label']


def dialog_features(chat_id, vertical, payload, target=''):
    msgs = json.loads(payload)
    n_buyer = sum(1 for m in msgs if not m['side'])
    seller_vals = [v for m in msgs if m['side'] for _, v in find_numbers(m['text'])]
    occ = buyer_occurrences(msgs)
    if not occ:
        return []
    values = [v for *_, v in occ]
    max_v, ranks = max(values), sorted(set(values), reverse=True)
    s_max = max(seller_vals) if seller_vals else None
    rows = []
    for k, (i, bi, m, v) in enumerate(occ):
        text = msgs[i]['text']
        full = text[m.start():m.end()].rstrip()
        left = text[max(0, m.start() - 30):m.start()].lower()
        right = text[m.end():m.end() + 20].lower()
        unit = m.group(2).strip().lower()
        base = {
            'chat_id': chat_id, 'vertical': vertical, 'target': target,
            'has_unit': int(bool(unit)),
            'unit_k': int(bool(unit) and bool(THOUSAND_RE.search(unit))),
            'unit_m': int(bool(MILLION_RE.search(unit))),
            'unit_cur': int(bool(re.search(r'р|₽', unit))),
            'logv': math.log10(v + 1),
            'is_max': int(v == max_v),
            'vrank': ranks.index(v),
            'nocc': len(occ),
            'nuniq': len(ranks),
            'ratio_max': (v + 1) / (max_v + 1),
            'bi': bi, 'bi_rev': n_buyer - 1 - bi, 'nb': n_buyer, 'nmsg': len(msgs),
            'occ_k': k, 'occ_rev': len(occ) - 1 - k,
            'rel_pos': m.start() / max(1, len(text)),
            'msg_len': len(text),
            'whole': int(re.sub(r'[\s?!.,]+', '', mask(text).replace('\x00', ''))
                         == re.sub(r'[\s?!.,]+', '', full)),
            'l_pos': int(bool(POS_WORDS.search(left))),
            'l_za': int(bool(re.search(r'(^|\W)за\s*$', left))),
            'l_do': int(bool(re.search(r'(^|\W)до\s*$', left))),
            'l_ot': int(bool(re.search(r'(^|\W)от\s*$', left))),
            'l_dash': int(left.rstrip().endswith(('-', '–'))),
            'l_neg': int(bool(NEG_LEFT.search(left))),
            'm_pos': int(bool(POS_WORDS.search(text.lower()))),
            'm_q': int('?' in text),
            's_n': len(seller_vals),
            's_same': int(any(abs(a - v) < 1e-6 for a in seller_vals)),
            's_max': math.log10(s_max + 1) if seller_vals else -1.0,
            'ratio_s': (v + 1) / (s_max + 1) if seller_vals else -1.0,
            's_higher': int(any(a > v for a in seller_vals)),
            'vcode': VERTICAL_CODE[vertical],
        }
        for name, rx in RIGHT_FLAGS.items():
            base['r_' + name] = int(bool(rx.search(right)))
        for kind, s in span_variants(text, m):
            rows.append({**base, 'text': s, 'label': int(s == target), 'typ': kind,
                         'ntok': len(s.split()), 'ends_dot': int(s.endswith('.')),
                         'ndig': sum(ch.isdigit() for ch in s),
                         'has_sep': int(bool(re.search(r'\d[ .,\xa0’]\d', s)))})
    return rows


def targets_of(df):
    return df['target'] if 'target' in df else pd.Series([''] * len(df), index=df.index)


def build_features(df):
    rows = []
    for cid, vert, payload, target in zip(df.chat_id, df.vertical, df.payload, targets_of(df)):
        rows.extend(dialog_features(cid, vert, payload, target))
    return pd.DataFrame(rows)


def feature_columns(F):
    return [c for c in F.columns if c not in META_COLS]


# ---------------------------------------------------------------- тексты для BERT
CAND_OPEN, CAND_CLOSE = '[ЦЕНА]', '[/ЦЕНА]'


def occurrence_texts(df, chars_before=1000, chars_after=400):
    """Одна строка на вхождение числа у покупателя: диалог с ролями, кандидат обёрнут в [ЦЕНА]...[/ЦЕНА].
    label = 1, если хотя бы один вариант границ этого вхождения совпадает с target."""
    rows = []
    for cid, vert, payload, target in zip(df.chat_id, df.vertical, df.payload, targets_of(df)):
        msgs = json.loads(payload)
        for k, (i, _, m, _) in enumerate(buyer_occurrences(msgs)):
            text = msgs[i]['text']
            full = text[m.start():m.end()].rstrip()
            marked = text[:m.start()] + CAND_OPEN + full + CAND_CLOSE + text[m.start() + len(full):]
            lines = [f"{'Продавец' if mm['side'] else 'Покупатель'}: {marked if j == i else mm['text']}"
                     for j, mm in enumerate(msgs)]
            dialog = ESCAPE_RE.sub('', '\n'.join(lines))
            pos = dialog.index(CAND_OPEN)
            snippet = dialog[max(0, pos - chars_before):pos + len(CAND_OPEN) + len(full) + len(CAND_CLOSE) + chars_after]
            rows.append({'chat_id': cid, 'vertical': vert, 'occ_k': k,
                         'bert_text': f'Категория: {VERTICAL_RU[vert]}\n{snippet}',
                         'label': int(target in {s for _, s in span_variants(text, m)})})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- границы без LightGBM
def _with_unit(F):
    """Добавляет к строкам-вариантам нормализованную единицу вхождения: '₽', 'т', 'тыс.', 'т.р.' ..."""
    key = pd.MultiIndex.from_arrays([F.chat_id, F.occ_k])
    core = F[F.typ == 0].set_index(['chat_id', 'occ_k']).text.reindex(key).to_numpy()
    full = F.groupby(['chat_id', 'occ_k']).text.agg(lambda s: max(s, key=len)).reindex(key).to_numpy()
    return F.assign(unit=[re.sub(r'\s+', ' ', f[len(c):]).strip().lower() for f, c in zip(full, core)])


def boundary_rule(F):
    """По размеченным вариантам: какой тип границ (0/1/2) чаще правильный —
    для каждой единицы и, запасной вариант, для пары (категория, есть ли единица)."""
    pos = _with_unit(F)
    pos = pos[pos.label == 1]
    rule = {}
    for keys, prefix in ((['unit'], 'u'), (['vertical', 'has_unit'], 'vh')):
        for k, s in pos.groupby(keys).typ.value_counts().items():
            k, typ = k[:-1], k[-1]
            rule.setdefault((prefix, *k), []).append(int(typ))  # value_counts уже по убыванию частоты
    return rule


def choose_variants(F, rule):
    """Один вариант границ на вхождение: chat_id, occ_k, text."""
    d = _with_unit(F)
    ranks = []
    for unit, vert, hu, typ in zip(d.unit, d.vertical, d.has_unit, d.typ):
        order = rule.get(('u', unit), []) + rule.get(('vh', vert, hu), []) + [0, 1, 2]
        ranks.append(order.index(typ))
    return (d.assign(r=ranks).sort_values(['chat_id', 'occ_k', 'r'], kind='mergesort')
             .drop_duplicates(['chat_id', 'occ_k'])[['chat_id', 'occ_k', 'text']].reset_index(drop=True))


def add_occurrence_feature(F, O, scores, name):
    """Переносит оценку вхождения (по ключу chat_id + occ_k) на все его варианты границ.
    Добавляет name и name_gap — отставание от лучшего вхождения в том же диалоге."""
    s = pd.Series(np.asarray(scores, dtype=float), index=pd.MultiIndex.from_arrays([O.chat_id, O.occ_k]))
    F = F.copy()
    F[name] = s.reindex(pd.MultiIndex.from_arrays([F.chat_id, F.occ_k])).to_numpy()
    F[name + '_gap'] = F[name] - F.groupby('chat_id')[name].transform('max')
    return F


# ---------------------------------------------------------------- метрика
def f1_by_vertical(df, pred):
    d = df[['vertical', 'target']].assign(pred=list(pred))
    scores = {}
    for v in VERTICALS:
        g = d[d.vertical == v]
        P = (g.pred != 'NONE').sum()
        T = (g.target != 'NONE').sum()
        C = ((g.pred == g.target) & (g.target != 'NONE')).sum()
        scores[v] = 2 * C / (P + T) if P + T else 0.0
    return scores


def score_report(df, pred, name):
    s = {k: round(v, 4) for k, v in f1_by_vertical(df, pred).items()}
    s['macro'] = round(float(np.mean(list(s.values()))), 4)
    return pd.Series(s, name=name)


# ---------------------------------------------------------------- LightGBM
def dialog_folds(F, n_folds=N_FOLDS):
    """{chat_id: номер фолда} — те же фолды, что GroupKFold по строкам-кандидатам в lgbm_baseline.ipynb."""
    fold_of = {}
    for f, (_, va) in enumerate(GroupKFold(n_splits=n_folds).split(F, groups=F['chat_id'])):
        fold_of.update(dict.fromkeys(F['chat_id'].iloc[va].unique(), f))
    return fold_of


def fit_models(F, features, seeds=None):
    models = []
    for seed in (SEEDS if seeds is None else seeds):
        ds = lgb.Dataset(F[features], F['label'], categorical_feature=['vcode'])
        models.append(lgb.train({**LGB_PARAMS, 'seed': seed}, ds, num_boost_round=NUM_BOOST_ROUND))
    return models


def predict_models(models, F, features):
    return np.mean([m.predict(F[features]) for m in models], axis=0)


def oof_scores(F, features, fold_of, seeds=None):
    fold = F['chat_id'].map(fold_of).to_numpy()
    oof = np.zeros(len(F))
    for f in np.unique(fold):
        tr, va = fold != f, fold == f
        oof[va] = predict_models(fit_models(F[tr], features, seeds), F[va], features)
    return oof


def best_candidates(F, scores):
    top = (F[['chat_id', 'text']].assign(score=scores)
           .sort_values('score', ascending=False, kind='mergesort')
           .drop_duplicates('chat_id'))
    return dict(zip(top.chat_id, zip(top.text, top.score)))


def predict_answers(df, best, thresholds):
    out = []
    for cid, vert in zip(df.chat_id, df.vertical):
        text, score = best.get(cid, ('NONE', -1.0))
        out.append(text if score > thresholds[vert] else 'NONE')
    return out


def tune_thresholds(df, best):
    thresholds = {}
    for v in VERTICALS:
        g = df[df.vertical == v]
        f1s = [f1_by_vertical(g, predict_answers(g, best, {v: t}))[v] for t in THRESHOLD_GRID]
        thresholds[v] = round(float(THRESHOLD_GRID[int(np.argmax(f1s))]), 3)
    return thresholds


def validate_lgb(train, val, F_train, F_val, features, fold_of, name, seeds=None):
    """Пороги — по OOF на train, модель — на всём train, оценка — на val."""
    thr = tune_thresholds(train, best_candidates(F_train, oof_scores(F_train, features, fold_of, seeds)))
    models = fit_models(F_train, features, seeds)
    pred_val = predict_answers(val, best_candidates(F_val, predict_models(models, F_val, features)), thr)
    return {'report': score_report(val, pred_val, name), 'thresholds': thr, 'models': models, 'pred_val': pred_val}


def final_predict(full, test, F_full, F_test, features, seeds=None):
    """Пороги по OOF на train+val, модель на train+val, ответы для test."""
    fold_of = dialog_folds(F_full)
    oof = oof_scores(F_full, features, fold_of, seeds)
    thr = tune_thresholds(full, best_candidates(F_full, oof))
    models = fit_models(F_full, features, seeds)
    pred = predict_answers(test, best_candidates(F_test, predict_models(models, F_test, features)), thr)
    return pred, thr


# ---------------------------------------------------------------- answer.csv
def write_answer(test, pred, path):
    answer = pd.DataFrame({'chat_id': test.chat_id, 'target_price': list(pred)})
    answer.to_csv(path, index=False, encoding='utf-8', lineterminator='\n')
    check = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(check.columns) == ['chat_id', 'target_price']
    assert len(check) == len(test) and check.chat_id.is_unique and set(check.chat_id) == set(test.chat_id)
    assert (check.target_price != '').all(), 'есть пустые ответы'
    assert check.target_price.tolist() == answer.target_price.tolist(), 'после чтения CSV строки изменились'
    buyer = {cid: '\n'.join(m['text'] for m in json.loads(p) if not m['side'])
             for cid, p in zip(test.chat_id, test.payload)}
    bad = [(c, t) for c, t in zip(check.chat_id, check.target_price) if t != 'NONE' and t not in buyer[c]]
    assert not bad, bad[:5]
    return f'{path}: {len(check)} строк, цен {(check.target_price != "NONE").sum()}, формат в порядке'
