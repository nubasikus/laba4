"""Дополнительный анализ сохранённых результатов. Только стандартная библиотека."""
import csv
import sys
from pathlib import Path
from collections import Counter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from lab4 import normalize


def align(a, b):
    """Минимальное число правок. При равенстве предпочитаем диагональ."""
    d = [list(range(len(b)+1))]
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(d[-1][j-1] + (x != y), d[-1][j]+1, row[-1]+1))
        d.append(row)
    i, j = len(a), len(b)
    edits = []
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (a[i-1] != b[j-1]):
            i, j = i-1, j-1
            edits.append(('ok' if a[i] == b[j] else 'S', a[i], b[j]))
        elif i and d[i][j] == d[i-1][j]+1:
            i -= 1
            edits.append(('D', a[i], ''))
        else:
            j -= 1
            edits.append(('I', '', b[j]))
    return edits[::-1]


def read(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def score(row, speaker):
    a, b = [normalize(row[k]) for k in ('transcript_manual','transcript_asr')]
    if not a:
        raise ValueError(row['clip_id'] + ': пустой эталон')
    edits = align(a.split(), b.split())
    # Число правок по словам и отдельно по символам.
    counts = Counter(op for op, _, _ in edits)
    result = dict(clip_id=row['clip_id'], speaker_id=speaker, words=len(a.split()),
                  S=counts['S'], D=counts['D'], I=counts['I'], chars=len(a),
                  char_errors=sum(op != 'ok' for op, _, _ in align(a, b)),
                  changed=int(row['pred_manual'] != row['pred_asr']),
                  category=row['category'], pred_manual=row['pred_manual'], pred_asr=row['pred_asr'])
    result.update(rates([result]))
    return result, edits


def rates(rows):
    t = Counter()
    for r in rows:
        t.update({k:v for k,v in r.items() if isinstance(v,int)})
    return dict(WER=round((t['S']+t['D']+t['I'])/t['words'],6),
                CER=round(t['char_errors']/t['chars'],6))


def classifier(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    model = make_pipeline(TfidfVectorizer(lowercase=False, ngram_range=(1,1), norm='l2'),
                          LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000))
    return model.fit([normalize(r['transcript_manual']) for r in train],
                     [r['category'] for r in train])


def main():
    import argparse
    from lab4 import audit
    parser = argparse.ArgumentParser(description='WER, CER и контроль уверенности классификатора')
    parser.add_argument('--threshold', type=float, default=0.30, help='Порог от 0 до 1')
    parser.add_argument('--color', action='store_true', help='Цветная разметка в терминале')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('Порог должен быть от 0 до 1')
    data, _, _ = audit(ROOT)
    test = {r['clip_id']:r for r in data if r['split']=='test'}
    model = classifier([r for r in data if r['split']=='train'])
    predictions = read('predictions.csv')
    if len(predictions)!=16 or {p['clip_id'] for p in predictions}!=set(test):
        parser.error('Повторите запуск lab4.py для всех 16 записей')
    rows, differences = [], []
    for p in predictions:
        source = test[p['clip_id']]
        texts = [normalize(p['transcript_'+k]) for k in ('manual','asr')]
        if (any(p[k]!=source[k] for k in ('category','transcript_manual'))
                or list(model.predict(texts)) != [p['pred_manual'],p['pred_asr']]):
            parser.error(p['clip_id'] + ' — проверьте данные и повторите запуск lab4.py')
        r, edits = score(p, source['speaker_id'])
        probs = model.predict_proba(texts)
        top, second = sorted(range(4),key=lambda i:-probs[1,i])[:2]
        confidence = probs[1,top]
        unknown = model[0].transform([texts[1]]).nnz == 0
        status = 'нет признаков' if unknown else 'ниже порога' if confidence < args.threshold else 'принято'
        r.update(manual_confidence=round(max(probs[0]),6),asr_confidence=round(confidence,6),
                 second_class=model.classes_[second],second_score=round(probs[1,second],6),
                 threshold=args.threshold,status=status,asr_correct=int(p['pred_asr']==p['category']))
        rows.append(r)
        tokens = []
        for op, a, b in edits:
            token = {'ok':a,'S':f'[{a}→{b}]','D':f'[-{a}]','I':f'[+{b}]'}[op]
            tokens.append(token)
            if args.color and op!='ok':
                color = {'S':33,'D':31,'I':32}[op]
                tokens[-1] = f'\033[{color}m{token}\033[0m'
        line = ' '.join(tokens)
        if args.color:
            import re
            print(p['clip_id'],line)
            line = re.sub(r'\x1b\[\d+m','',line)
        differences.append(p['clip_id']+'\n'+line)
    lines = ['Дополнение к ЛР 4 · распознавание речи и классификация',
             '', '1. Ошибки Vosk на тестовых записях']
    for speaker in ['']+sorted({r['speaker_id'] for r in rows}):
        group = [r for r in rows if not speaker or r['speaker_id']==speaker]
        v = rates(group)
        s,d,i,n,c,m = [sum(r[k] for r in group) for k in ('S','D','I','words','char_errors','chars')]
        lines.append(f"{speaker or 'Все'} · {len(group)} WAV · WER {v['WER']:.2%} ({s+d+i}/{n}) · "
                     f"CER {v['CER']:.2%} ({c}/{m}) · замен {s}, пропусков {d}, вставок {i}")
    lines += ['S01 представлен только в train. У S02 в test только публикация, у S03 — три другие категории.',
              'Вклад голоса нельзя отделить от темы обращения. Сравнение описывает только эти записи.',
              '', f'2. Уверенность в категории по тексту Vosk · порог {args.threshold:.1%}']
    review = sorted([r for r in rows if r['status']!='принято'],key=lambda r:r['asr_confidence'])
    for title, group in [('На проверку',review),('Принято',[r for r in rows if r['status']=='принято'])]:
        lines.append(f"{title} — {len(group)} из {len(rows)}, ошибок классификации — {sum(1-r['asr_correct'] for r in group)}")
    lines += ['Пометка не исправляет предсказание. Уверенность модели не гарантирует верный ответ.',
              '', 'Очередь ручной проверки от меньшей уверенности к большей']
    lines += [f"{r['clip_id']} · {r['pred_asr']} {r['asr_confidence']:.2%} · второй вариант {r['second_class']} {r['second_score']:.2%} · эталон {r['category']} · {r['status']}" for r in review] or ['Нет заявок']
    text = '\n'.join(lines)
    print(text)
    (OUT/'summary.txt').write_text(text+'\n',encoding='utf-8')
    (OUT/'errors.txt').write_text('[эталон→Vosk] замена, [-слово] пропуск, [+слово] вставка\n\n'+'\n\n'.join(differences),encoding='utf-8')
    with (OUT/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
