import argparse
import csv
import json
import os
import unicodedata
import wave
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CLASSES = ("publish", "moderation", "chat", "promotion")
SPLITS = ("train", "test")
PLAN_FIELDS = ("clip_id", "wav_path", "speaker_id", "card_id", "category",
               "split", "transcript_manual")
FIXED_FIELDS = ("clip_id", "wav_path", "card_id", "category", "split")
PREDICTION_FIELDS = ("clip_id", "category", "transcript_manual", "transcript_asr",
                     "pred_manual", "pred_asr")


def read_csv(path, expected_fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(expected_fields):
            raise ValueError(f"{path.name}: неверные столбцы CSV")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}, строка {reader.line_num}: неверное число полей")
            rows.append((reader.line_num, row))
        return rows


def unique_index(rows, field, filename):
    index = {}
    for line, row in rows:
        value = row[field]
        if not value.strip() or value in index:
            raise ValueError(f"{filename}, строка {line}: пустое или повторное поле {field} ({value!r})")
        index[value] = row
    return index


def check_wav(path, label):
    try:
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                    audio.getcomptype()) != (1, 2, 16000, "NONE"):
                return f"{label}: требуется WAV PCM 16 бит, моно, 16000 Гц"
            frames = audio.getnframes()
            if frames < 1 or len(audio.readframes(frames)) != 2 * frames:
                return f"{label}: WAV пустой или данные обрезаны"
    except (OSError, EOFError, wave.Error) as error:
        return f"{label}: WAV не читается ({error})"
    return None


def audit(root):
    plan = read_csv(root / "plan.csv", PLAN_FIELDS)
    dataset = read_csv(root / "dataset.csv", PLAN_FIELDS)
    cards = read_csv(root / "cards.csv",
                     ("card_id", "category", "category_name", "split", "scenario"))
    card_index = unique_index(cards, "card_id", "cards.csv")
    plan_index = unique_index(plan, "clip_id", "plan.csv")
    dataset_index = unique_index(dataset, "clip_id", "dataset.csv")
    for field in ("wav_path", "card_id"):
        unique_index(dataset, field, "dataset.csv")
    if plan_index.keys() != dataset_index.keys():
        missing = sorted(plan_index.keys() - dataset_index.keys())
        extra = sorted(dataset_index.keys() - plan_index.keys())
        raise ValueError(f"dataset.csv: пропущены clip_id {missing}, лишние clip_id {extra}")
    if card_index.keys() != {row["card_id"] for _, row in dataset}:
        raise ValueError("dataset.csv: набор card_id не совпадает с cards.csv")
    errors = []
    counts = Counter()
    speakers = Counter()
    for line, row in dataset:
        clip = row["clip_id"]
        label = f"dataset.csv, строка {line}, {clip}"
        category, split = row["category"], row["split"]
        different = [key for key in FIXED_FIELDS if row[key] != plan_index[clip][key]]
        if different:
            errors.append(f"{label}: поля {', '.join(different)} отличаются от plan.csv")
        card = card_index[row["card_id"]]
        if category != card["category"] or split != card["split"]:
            errors.append(f"{label}: категория или часть выборки отличается от cards.csv")
        if category not in CLASSES or split not in SPLITS:
            errors.append(f"{label}: неизвестная категория или часть выборки")
        counts[split, category] += 1
        speaker = row["speaker_id"].strip()
        if not speaker:
            errors.append(f"{label}: не заполнен speaker_id")
        speakers[split, speaker] += 1
        if not row["transcript_manual"].strip():
            errors.append(f"{label}: не заполнен transcript_manual")
        if row["wav_path"] != f"audio/{clip}.wav" or "/" in clip or "\\" in clip:
            errors.append(f"{label}: неверный путь WAV {row['wav_path']!r}")
        else:
            error = check_wav(root / row["wav_path"], row["wav_path"])
            if error:
                errors.append(error)
    if counts != Counter({(split, category): 4 for split in SPLITS for category in CLASSES}):
        errors.append("dataset.csv: требуется по четыре WAV каждого класса в train и в test")
    if errors:
        raise ValueError("\n".join(errors))
    return [dataset_index[clip] for clip in plan_index], counts, speakers


def normalize(text):
    text = "".join(" " if unicodedata.category(char).startswith("P") else char
                   for char in text.lower())
    return " ".join(text.split())


def recognize(path, model, recognizer_type):
    segments = []
    with wave.open(str(path), "rb") as audio:
        recognizer = recognizer_type(model, audio.getframerate())
        while chunk := audio.readframes(4000):
            if recognizer.AcceptWaveform(chunk):
                segments.append(json.loads(recognizer.Result())["text"])
        segments.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(text for text in segments if text)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def evaluate(root, rows, model_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.pipeline import make_pipeline
    from vosk import KaldiRecognizer, Model, SetLogLevel

    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    classifier = make_pipeline(
        TfidfVectorizer(lowercase=False, ngram_range=(1, 1), norm="l2"),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
    )
    classifier.fit([normalize(row["transcript_manual"]) for row in train],
                   [row["category"] for row in train])
    SetLogLevel(-1)
    # Vosk 0.3.45 on Windows can fail to open a model by a Cyrillic path.
    working_directory = Path.cwd()
    os.chdir(model_path)
    try:
        model = Model(model_path=".")
    except Exception as error:
        raise ValueError(f"{model_path}: не удалось загрузить модель Vosk") from error
    finally:
        os.chdir(working_directory)
    manual = [row["transcript_manual"] for row in test]
    asr = [recognize(root / row["wav_path"], model, KaldiRecognizer) for row in test]
    truth = [row["category"] for row in test]
    pred_manual = classifier.predict([normalize(text) for text in manual])
    pred_asr = classifier.predict([normalize(text) for text in asr])

    predictions = list(zip([row["clip_id"] for row in test], truth, manual, asr,
                           pred_manual, pred_asr, strict=True))
    write_csv(root / "predictions.csv", PREDICTION_FIELDS, predictions)
    for name, predicted in (("manual", pred_manual), ("asr", pred_asr)):
        matrix = confusion_matrix(truth, predicted, labels=CLASSES)
        write_csv(root / f"confusion_{name}.csv", ("true_category", *CLASSES),
                  ([category, *cells] for category, cells in zip(CLASSES, matrix, strict=True)))

    manual_f1 = f1_score(truth, pred_manual, labels=CLASSES, average="macro", zero_division=0)
    asr_f1 = f1_score(truth, pred_asr, labels=CLASSES, average="macro", zero_division=0)
    changed = [p[0] for p in predictions if p[4] != p[5]]
    manual_errors = [p[0] for p in predictions if p[4] != p[1]]
    new_errors = [p[0] for p in predictions if p[4] == p[1] and p[5] != p[1]]
    print(f"Macro-F1 (ручной текст) = {manual_f1:.6f}")
    print(f"Macro-F1 (Vosk) = {asr_f1:.6f}")
    print(f"Разность (Vosk минус ручной текст) = {asr_f1 - manual_f1:+.6f}")
    print(f"Смены класса ({len(changed)}): {', '.join(changed) or 'нет'}")
    print(f"Пустые расшифровки Vosk: {asr.count('')}")
    print(f"Ошибки на ручном тексте: {', '.join(manual_errors) or 'нет'}")
    print(f"Новые ошибки после Vosk: {', '.join(new_errors) or 'нет'}")
    print("Три записи для разбора:")
    examples = sorted(predictions, key=lambda p: p[1] == p[4] == p[5])[:3]
    for clip, category, text, decoded, prediction_manual, prediction_asr in examples:
        print(f"{clip} (истинный класс {category})")
        print(f"  Ручной текст [{prediction_manual}]: {text}")
        print(f"  Vosk [{prediction_asr}]: {decoded or '«»'}")


def main():
    parser = argparse.ArgumentParser(description="ЛР № 4, вариант 6. Голосовая диспетчерская")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "vosk-model-small-ru-0.22",
                        help="путь к распакованной русской модели Vosk")
    args = parser.parse_args()
    try:
        rows, counts, speakers = audit(ROOT)
        for category in CLASSES:
            print(f"{category}: train={counts['train', category]}, test={counts['test', category]}")
        speaker_ids = {speaker for _, speaker in speakers}
        print(f"Дикторов: {len(speaker_ids)}")
        for speaker in sorted(speaker_ids):
            print(f"{speaker}: train={speakers['train', speaker]}, test={speakers['test', speaker]}")
        new_voices = sorted(s for s in speaker_ids if speakers["test", s] and not speakers["train", s])
        if new_voices:
            print(f"Дикторы test, отсутствующие в train: {', '.join(new_voices)}")
        else:
            print("Все дикторы test есть в train. Качество на новых голосах не оценивалось.")
        if not all((args.model / folder).is_dir() for folder in ("am", "conf")):
            raise ValueError(f"{args.model}: не найдены папки am и conf модели Vosk")
        evaluate(ROOT, rows, args.model)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
