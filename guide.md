# Генерация пар «исходник → переписанный текст»: 20 направлений, 20 000 запросов

## 0. Что вы получите на выходе

**Три файла:**

| Файл | Содержимое | Размер |
|---|---|---|
| `data/pairs/tasks.jsonl` | 20 000 задач «переписать source в target_style» | 20 000 строк |
| `data/pairs/responses.jsonl` | Сырые ответы API (все успешные) | 12 000–20 000 строк |
| `data/pairs/pairs.jsonl` | Пары, прошедшие фильтр (стиль + смысл) | **12 000–14 000 строк** |
| `data/pairs/sft.jsonl` | Финальный формат `messages` для `SFTTrainer` | ~12 000–14 000 строк |

**Формат записи в `pairs.jsonl`:**

```json
{"source": "...", "target": "...", "source_style": "formal", "target_style": "casual", "source_score": 0.08, "target_score": 0.94, "cosine": 0.91}
```

---

## 1. Почему 20 направлений, а не 10

**5 стилей × 5 = 25 пар**, из них **5 — «стиль → тот же стиль»** (formal→formal и т.д.), они бесполезны. Остаётся **20 осмысленных направлений**.

**Прошлый план (10 направлений)** был компромиссом при бюджете 10 000: 1000 запросов на направление, но только «хабы» (formal, casual, publicistic) + один луч от каждого специализированного (academic, artistic).

**Новый план (20 направлений)** при 20 000 запросов даёт **те же 1000 запросов на направление**, но **полное покрытие** — модель увидит **все переходы**, а не только «из хабов наружу».

**Плюсы:**
- Модель после SFT умеет переключать **любой стиль в любой**, а не только «formal → casual».
- **12 000–14 000 пар** после фильтра — с запасом на SFT + DPO.

**Минусы, которые нужно принять:**
- **Yield по направлениям будет разный** (40–80%): «трудные» направления (casual → academic, artistic → academic, formal → artistic) дадут меньше пар.
- **Дисбаланс в датасете**: 6 «лёгких» направлений дадут ~60–70% пар, 14 «трудных» — ~30–40%. Модель будет лучше делать «formal → casual», чем «casual → academic». Это нормально для первого SFT.
- **20 000 запросов** — если квота кончится на 15-й тысяче, **у вас будет 15 000 пар из 20 направлений** (благодаря `random.shuffle` в `tasks.jsonl`).

---

## 2. Распределение бюджета

**20 000 ÷ 20 = 1000 запросов на направление.**

| Направление | Запросов | Ожидаемо пар (yield) |
|---|---|---|
| formal → casual | 1000 | 700–800 |
| formal → academic | 1000 | 600–700 |
| formal → publicistic | 1000 | 700–800 |
| formal → artistic | 1000 | **500–600** (трудное) |
| casual → formal | 1000 | 700–800 |
| casual → academic | 1000 | **500–600** (трудное) |
| casual → publicistic | 1000 | 600–700 |
| casual → artistic | 1000 | 600–700 |
| academic → formal | 1000 | 700–800 |
| academic → casual | 1000 | 600–700 |
| academic → publicistic | 1000 | 700–800 |
| academic → artistic | 1000 | **500–600** (трудное) |
| publicistic → formal | 1000 | 700–800 |
| publicistic → casual | 1000 | 700–800 |
| publicistic → academic | 1000 | 600–700 |
| publicistic → artistic | 1000 | **500–600** (трудное) |
| artistic → formal | 1000 | 700–800 |
| artistic → casual | 1000 | 700–800 |
| artistic → academic | 1000 | **500–600** (трудное) |
| artistic → publicistic | 1000 | 600–700 |
| **ИТОГО** | **20 000** | **~12 000–14 000** |

**«Трудные» направления** (5 штук, yield 40–55%): `formal → artistic`, `casual → academic`, `academic → artistic`, `publicistic → artistic`, `artistic → academic`. Причина: LLM приходится «выдумывать» структуру, которой нет в исходнике (методологию для casual → academic, метафоры для formal → artistic), и `cosine` падает.

**Если после первого прогона «трудные» направления дают < 30% yield** — не тратьте на них вторую тысячу. **Лучше перераспределить** остаток на «лёгкие» направления (formal → casual, casual → formal и т.д.).

---

## 3. Подготовка пула исходников

### 3.1. Отфильтровать `data/score/*.csv` по `dominant == style`

```python
import pandas as pd
from pathlib import Path

Path("data/clean").mkdir(parents=True, exist_ok=True)

for style in ["formal", "casual", "academic", "publicistic", "artistic"]:
    df = pd.read_csv(f"data/score/{style}.csv")
    clean = df[df["dominant"] == style].reset_index(drop=True)
    clean.to_csv(f"data/clean/{style}.csv", index=False, quoting=1, encoding="utf-8")
    print(f"{style}: {len(clean)}")
```

**Ожидаемые числа** (по вашему последнему прогону):

| Стиль | Чистых исходников | Хватит на 4 направления × 1000? |
|---|---|---|
| formal | 1987 | ✅ (нужно 4000, но можно переиспользовать) |
| artistic | 1984 | ✅ |
| publicistic | 1419 | ⚠️ (нужно 4000, но 1000 хватит) |
| casual | 1193 | ⚠️ |
| academic | 845 | ⚠️ (нужно 4000, но 1000 хватит) |

**Важно:** у вас **не хватит** чистых исходников на 4 × 1000 для каждого стиля (нужно 4000, есть 845–1987). Это **не проблема**, потому что **один исходник можно переписывать в разные целевые стили**. Например, один `formal`-исходник идёт в 4 задачи: formal→casual, formal→academic, formal→publicistic, formal→artistic. То есть **из 1987 formal-исходников можно сделать 7948 задач** (4 направления × 1987).

### 3.2. Схема «один исходник → несколько целевых стилей»

```python
import pandas as pd
import json
import random
from pathlib import Path

STYLES = ["formal", "casual", "academic", "publicistic", "artistic"]
N_PER_DIRECTION = 1000   # 1000 запросов на направление

Path("data/pairs").mkdir(parents=True, exist_ok=True)

tasks = []

for src_style in STYLES:
    df = pd.read_csv(f"data/clean/{src_style}.csv")
    n_src = len(df)

    # сколько исходников нужно на одно направление
    need = min(N_PER_DIRECTION, n_src)

    # берём need исходников и переписываем каждый в 4 других стиля
    sample = df.sample(n=need, random_state=42).reset_index(drop=True)

    for tgt_style in STYLES:
        if tgt_style == src_style:
            continue

        for _, row in sample.iterrows():
            tasks.append({
                "source": row["text"],
                "source_style": src_style,
                "target_style": tgt_style,
            })

random.seed(42)
random.shuffle(tasks)

with open("data/pairs/tasks.jsonl", "w", encoding="utf-8") as f:
    for t in tasks:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")

print(f"Всего задач: {len(tasks)}")
```

**Что это даёт:**

- Для `formal` (1987 исходников): нужно 1000 исходников × 4 направления = **4000 задач** (формально `N_PER_DIRECTION = 1000` на направление, 4 направления = 4000 задач). Из 1000 исходников каждый идёт в 4 направления — итого 4000 задач.
- Для `academic` (845): 845 исходников × 4 направления = **3380 задач** (меньше 4000, потому что исходников не хватает). Это **нормально** — на academic-направления будет меньше пар.
- **Итого:** ~(1000+1000+1000+1000+845) × 4 ≈ **19 380 задач** — почти 20 000.

**Если хотите ровно 20 000** — поднимите `N_PER_DIRECTION` до 1000 для `formal`/`casual`/`publicistic`/`artistic` и **дублируйте часть `academic`-исходников** (один исходник → 4 направления, но с разными `random_state`, чтобы получить разные сэмплы). Или просто **смиритесь с 19 380** — это не критично.

---

## 4. Few-shot: эталоны для каждого целевого стиля

### 4.1. Взять по 3 эталона из `styles.csv`

```python
import pandas as pd
import json

df = pd.read_csv("data/styles/styles-1.csv")

FEWSHOT = {}
for style in ["formal", "casual", "academic", "publicistic", "artistic"]:
    top = df.sort_values(style, ascending=False).head(3)
    FEWSHOT[style] = top["text"].tolist()

with open("data/pairs/fewshot.json", "w", encoding="utf-8") as f:
    json.dump(FEWSHOT, f, ensure_ascii=False, indent=2)

print({k: len(v) for k, v in FEWSHOT.items()})
```

**Почему это критично:** без few-shot LLM понимает «разговорный» по-своему (может добавить мат, сленг, которого нет в вашем датасете). С few-shot из **ваших** примеров она подстраивается под **вашу** шкалу стиля.

**Особенно важно для «трудных» направлений** (`casual → academic`, `formal → artistic`): few-shot показывает LLM **как именно** академический текст выглядит в вашей разметке, а не «академический вообще».

### 4.2. Формирование messages

```python
import json

with open("data/pairs/fewshot.json", encoding="utf-8") as f:
    FEWSHOT = json.load(f)

STYLE_NAMES_RU = {
    "formal":      "официально-деловой",
    "casual":      "разговорный",
    "academic":    "академический (научный)",
    "publicistic": "публицистический",
    "artistic":    "художественный",
}

def build_messages(source: str, target_style: str) -> list[dict]:
    examples = FEWSHOT[target_style]

    few_shot_text = "\n\n".join(
        f"Пример {i+1}:\n{ex}" for i, ex in enumerate(examples)
    )

    system = (
        "Ты — редактор. Перепиши текст в указанном стиле. "
        "Сохрани смысл, факты, имена и цифры. "
        "Не добавляй пояснений и не комментируй свою работу. "
        "Верни только переписанный текст."
    )

    user = (
        f"Стиль: {STYLE_NAMES_RU[target_style]}.\n\n"
        f"Образцы этого стиля:\n{few_shot_text}\n\n"
        f"Текст для переписывания:\n{source}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
```

---

## 5. Вызов API: кэш, resume, retry

### 5.1. Кэш — обязательно

**Каждый успешный ответ сохраняйте немедленно.** Если процесс упадёт на 15 000-м запросе, вы не должны потерять 15 000 пар и заново тратить квоту.

```python
import json
from pathlib import Path

RESPONSES_FILE = Path("data/pairs/responses.jsonl")
RESPONSES_FILE.parent.mkdir(parents=True, exist_ok=True)

def append_response(task: dict, response_text: str):
    record = {
        "source": task["source"],
        "source_style": task["source_style"],
        "target_style": task["target_style"],
        "target": response_text.strip(),
    }
    with open(RESPONSES_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
```

### 5.2. Resume — пропускать уже обработанные

```python
def load_done() -> set:
    done = set()
    if RESPONSES_FILE.exists():
        with open(RESPONSES_FILE, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["source"], r["target_style"]))
    return done
```

### 5.3. Retry с экспоненциальной задержкой

```python
import time
import httpx

def call_api(messages: list[dict], model: str, api_key: str, base_url: str,
             max_retries: int = 3) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.8,
        "top_p": 0.9,
        "max_tokens": 600,
    }

    for attempt in range(max_retries):
        try:
            r = httpx.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=120.0,
            )

            if r.status_code == 429:
                wait = 2 ** attempt * 5
                print(f"  429, ждём {wait}с...")
                time.sleep(wait)
                continue

            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

        except (httpx.HTTPError, KeyError, IndexError) as e:
            wait = 2 ** attempt * 3
            print(f"  ошибка ({type(e).__name__}), попытка {attempt+1}/{max_retries}, ждём {wait}с")
            time.sleep(wait)

    raise RuntimeError(f"Не удалось получить ответ после {max_retries} попыток")
```

**`429` (rate limit)** — это **не потраченный запрос**. Retry не съедает квоту. **`5xx`** — тоже. Реально тратятся только **успешные `200`-ответы**.

### 5.4. Основной цикл

```python
import os
from tqdm import tqdm

API_KEY = os.environ["API_KEY"]
BASE_URL = os.environ.get("API_BASE_URL", "https://api.example.com/v1")
MODEL = os.environ.get("API_MODEL", "qwen3-4b")

with open("data/pairs/tasks.jsonl", encoding="utf-8") as f:
    tasks = [json.loads(line) for line in f]

done = load_done()
remaining = [t for t in tasks if (t["source"], t["target_style"]) not in done]

print(f"Осталось: {len(remaining)} из {len(tasks)}")

for i, task in enumerate(tqdm(remaining, desc="API")):
    messages = build_messages(task["source"], task["target_style"])

    try:
        target = call_api(messages, MODEL, API_KEY, BASE_URL)
    except RuntimeError as e:
        print(f"  пропуск задачи {i}: {e}")
        continue

    if not target or len(target.strip()) < 20:
        print(f"  пустой ответ на задаче {i}, пропуск")
        continue

    append_response(task, target)

    time.sleep(1.0)   # мягкий rate limit; уберите, если ваш API не режет
```

**Про `time.sleep(1.0)`:** 20 000 × 1 секунда = **5.5 часов**. Если ваш API не режет по частоте, уберите — будет **30–60 минут**.

**Если API работает параллельно** (4–8 воркеров) — можно запустить `concurrent.futures.ThreadPoolExecutor`, но тогда нужен **общий счётчик** запросов, чтобы не превысить 20 000, и **общий lock** на `append_response` (многопоточная запись в файл).

---

## 6. Фильтрация пар

### 6.1. Три условия

```python
from src.validate.predict import score
from src.validate.embed import embed
import numpy as np

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def pair_ok(source: str, target: str, target_style: str) -> tuple[bool, dict]:
    s_src = score(source)
    s_tgt = score(target)

    emb_src = embed([source])[0]
    emb_tgt = embed([target])[0]
    cos = cosine(emb_src, emb_tgt)

    ok = (
        s_tgt[target_style] > 0.8      # целевой стиль достигнут
        and s_src[target_style] < 0.3  # исходник не был в целевом стиле
        and cos > 0.85                 # смысл сохранён
    )

    return ok, {
        "source_score": round(s_src[target_style], 3),
        "target_score": round(s_tgt[target_style], 3),
        "cosine": round(cos, 3),
    }
```

### 6.2. Прогон по `responses.jsonl`

```python
IN = "data/pairs/responses.jsonl"
OUT = "data/pairs/pairs.jsonl"

kept = 0
dropped = 0
drop_reasons = {"style": 0, "source_already": 0, "semantic": 0}

with open(IN, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
    for line in tqdm(fin, desc="filter"):
        r = json.loads(line)

        ok, info = pair_ok(r["source"], r["target"], r["target_style"])

        if ok:
            fout.write(json.dumps({**r, **info}, ensure_ascii=False) + "\n")
            kept += 1
        else:
            dropped += 1
            if info["target_score"] <= 0.8:
                drop_reasons["style"] += 1
            elif info["source_score"] >= 0.3:
                drop_reasons["source_already"] += 1
            else:
                drop_reasons["semantic"] += 1

print(f"Оставлено: {kept}, отброшено: {dropped}")
print(f"Причины: {drop_reasons}")
```

### 6.3. Yield по каждому направлению — **обязательно**

```python
import pandas as pd

df = pd.read_json("data/pairs/pairs.jsonl", lines=True)
total = pd.read_json("data/pairs/responses.jsonl", lines=True)

yield_table = (
    total.groupby(["source_style", "target_style"]).size().rename("total")
    .to_frame()
    .join(
        df.groupby(["source_style", "target_style"]).size().rename("kept"),
        how="left"
    )
    .fillna(0)
)
yield_table["yield_%"] = (yield_table["kept"] / yield_table["total"] * 100).round(1)

print(yield_table.sort_values("yield_%").to_string())
```

**Что смотреть:**
- **yield > 60%** — направление работает, пара идёт в SFT.
- **yield 40–60%** — приемлемо, но пара «слабее».
- **yield < 40%** — направление проблемное. Варианты: (а) не использовать в первом SFT; (б) добавить ещё запросов; (в) улучшить few-shot.

**Ожидаемая картина** (по опыту):
- `formal → casual`, `casual → formal`, `publicistic → formal`, `artistic → casual` — yield 65–80%.
- `formal → publicistic`, `academic → publicistic`, `publicistic → casual` — yield 55–70%.
- `formal → artistic`, `casual → academic`, `artistic → academic` — yield **35–55%** (трудные).

### 6.4. Даунсэмплинг «лёгких» направлений (опционально)

Если после фильтра в датасете **перекос** (одни направления по 800 пар, другие по 300), можно **даунсэмплировать** «лёгкие» до ~500–600, чтобы датасет был ровнее:

```python
import pandas as pd
from pathlib import Path

df = pd.read_json("data/pairs/pairs.jsonl", lines=True)

TARGET_PER_DIRECTION = 500   # сколько пар хотим на каждое направление

balanced = []
for (src, tgt), group in df.groupby(["source_style", "target_style"]):
    n = min(len(group), TARGET_PER_DIRECTION)
    balanced.append(group.sample(n=n, random_state=42))

df_balanced = pd.concat(balanced, ignore_index=True)
df_balanced.to_json("data/pairs/pairs_balanced.jsonl", orient="records", lines=True, force_ascii=False)

print(f"После балансировки: {len(df_balanced)} пар")
```

**Зачем:** если 4 «лёгких» направления дают 700 пар каждое, а 6 «трудных» — по 300, то в SFT модель увидит **больше** «лёгких» примеров. Даунсэмплинг выравнивает — модель учится на **всех** направлениях примерно одинаково.

**Но:** если вы **не уверены**, что «трудные» направления вообще нужны — **не балансируйте**, а **отбросьте** те, где yield < 40%. Это проще и честнее.

---

## 7. Финальный датасет для SFT

```python
import json

SFT_OUT = "data/pairs/sft.jsonl"

SYSTEM = (
    "Ты — редактор. Перепиши текст в указанном стиле. "
    "Сохрани смысл, факты, имена и цифры. "
    "Верни только переписанный текст."
)

with open("data/pairs/pairs.jsonl", encoding="utf-8") as fin, \
     open(SFT_OUT, "w", encoding="utf-8") as fout:

    for line in fin:
        r = json.loads(line)

        record = {
            "messages": [
                {"role": "system",    "content": SYSTEM},
                {"role": "user",      "content": f"Стиль: {r['target_style']}.\nТекст: {r['source']}"},
                {"role": "assistant", "content": r["target"]},
            ]
        }

        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
```

**Готово.** `data/pairs/sft.jsonl` — вход для `SFTTrainer` из `trl`.

---

## 8. Чеклист перед запуском на полную квоту

- [ ] `data/clean/*.csv` — по 800+ чистых исходников на стиль (у вас: formal 1987, artistic 1984, publicistic 1419, casual 1193, academic 845 — **хватает**).
- [ ] `PLAN` — 20 направлений (все пары `s != t`).
- [ ] `tasks.jsonl` — **~19 400–20 000 задач** (по 1000 на направление, кроме `academic`, где 845 × 4).
- [ ] `tasks.jsonl` **перемешан** (`random.shuffle`) — чтобы обрыв на 10-й тысяче дал пары **всех** направлений, а не только formal → casual.
- [ ] `fewshot.json` — по 3 эталона на стиль из `styles.csv`.
- [ ] `responses.jsonl` — создан пустым (или частично заполнен).
- [ ] `API_KEY`, `API_BASE_URL`, `API_MODEL` — в переменных окружения.
- [ ] Retry с 429 и 5xx — реализован.
- [ ] `append_response` — пишет **каждый** успешный ответ сразу.
- [ ] Resume — пропускает уже обработанные пары при перезапуске.
- [ ] **Проба на 100 парах** (по 5 на направление) — yield проверен, промпт работает.
- [ ] **Проба на 1000 парах** (по 50 на направление) — yield стабилен, «трудные» направления не провалились в 0.

---

## 9. Бюджет времени

| Этап | Время | Запросов |
|---|---|---|
| Подготовка `clean`, `tasks`, `fewshot` | 40 мин | 0 |
| Проба на 100 парах | 20 мин | 100 |
| **Проба на 1000 парах** | 1–2 ч | 1 000 |
| **Полная генерация 19 000 пар** | **5–6 ч** (при 1 req/s) / **30–60 мин** (без rate limit) | **19 000** |
| Фильтр 20 000 пар (RuBERT на CPU, `THREADS=2`) | 1–1.5 ч | 0 |
| Даунсэмплинг + `sft.jsonl` | 10 мин | 0 |
| **ИТОГО** | **~8–10 ч** (с rate limit) | **20 000** |

---

## 10. Что делать после SFT

1. **Проверить модель на 20 направлениях.** Прогнать по 5 исходников каждого стиля через обученную LoRA в каждый целевой стиль, оценить `score(target)[target_style]` — должно быть > 0.7.
2. **DPO с детектором.** Сгенерировать 2–4 кандидата на исходник, прогнать через **ансамбль** детекторов (FastDetectGPT + Binoculars + RoBERTa-детектор), составить `chosen / rejected` (chosen — с меньшим AI-score), обучить DPO поверх SFT.
3. **Проверить после DPO:** стиль не слетел? `score(target)[target_style]` > 0.7? `cosine(source, target)` > 0.8? Если стиль слетел — уменьшить `β` в DPO или добавить стилевой штраф в reward.

---

## 11. Частые ошибки

| Ошибка | Последствие | Как избежать |
|---|---|---|
| Нет кэша ответов | Падение на 15 000-м = потеря 15 000 пар и квоты | `append_response` после каждого успешного вызова |
| Нет resume | Перезапуск тратит квоту заново | `load_done()` + фильтр `remaining` |
| `tasks.jsonl` не перемешан | Обрыв на 10 000 = только formal → casual | `random.shuffle(tasks)` |
| Few-shot не из ваших данных | LLM понимает стиль иначе, yield падает до 30% | `FEWSHOT` из `styles.csv` |
| `temperature = 1.5` | Текст бессвязный, cosine падает | `temperature = 0.7–0.9`, `top_p = 0.9` |
| Нет фильтра `source_score < 0.3` | Пары «formal → formal» бесполезны | Оба условия: target > 0.8 **и** source < 0.3 |
| Фильтр по всем 5 шкалам (`>0.8 / <0.3`) | Убивает academic и publicistic | Только по целевой шкале |
| Не считать yield по направлениям | Не понятно, почему после SFT модель «хромает» на casual → academic | `yield_table` после фильтра |
| Тратить все 20 000 без пробы | Промпт может не работать → 20 000 в мусор | **100 пар → 1000 пар → 19 000** |

---

## 12. Итог

**20 000 запросов × 20 направлений = 12 000–14 000 пар после фильтра.** Это:
- **полное покрытие** всех переходов стилей (любой → любой),
- **достаточно** для первого SFT-LoRA (2–3 эпохи, QLoRA, r=16),
- **запас** на DPO с детектором.

**Главное правило:** **не тратьте квоту, пока не убедились на 100–1000 парах, что промпт и фильтр работают.** 100 запросов — это 0.5% бюджета, но они дают 90% информации о том, будет ли работать весь пайплайн. Если yield на 100 парах < 40% — правьте промпт. Если на 1000 парах «трудные» направления дают < 30% — **отбросьте их** и перераспределите запросы на «лёгкие».

**Реалистичное ожидание после SFT:** 12–15 направлений работают хорошо (`r > 0.85`), 3–5 — приемлемо (`r 0.7–0.85`), 1–3 — слабо (`r < 0.7`, скорее всего `casual → academic`, `artistic → academic`, `formal → artistic`). Это **нормально** — не все переходы стилей одинаково реалистичны.