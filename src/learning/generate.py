from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

from tqdm import tqdm

import requests

import json
import time
import re

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# URL = "https://request.tail1af8d9.ts.net"
# URL = "http://127.0.0.1:5000"
URL = "https://ge3.pythonanywhere.com"
MODEL = "gemini-3.5-flash-lite"  # gemini-4-hydrogen

REQUEST_ENDPOINT = f"{URL.rstrip('/')}/api/ai/request"
STATUS_ENDPOINT = f"{URL.rstrip('/')}/api/ai/status"

POLL_INTERVAL = 1.5
POLL_TIMEOUT = 300
SERVER_RETRIES = 5

TASKS_FILE = Path("data/learning/tasks.jsonl")

RESPONSES_FILE = Path("data/learning/responses.jsonl")
RESPONSES_FILE.parent.mkdir(parents=True, exist_ok=True)

with open("data/learning/templates.json", encoding="utf-8") as f:
    TEMPLATES = json.load(f)

STYLE_NAMES_RU = {
    "formal":      "официально-деловой",
    "casual":      "разговорный",
    "academic":    "академический (научный)",
    "publicistic": "публицистический",
    "artistic":    "художественный",
}

STYLE_DESC = {
    "formal": (
        "Официально-деловой. Признаки: пассивные конструкции, канцелярская лексика "
        "(«осуществляется», «в соответствии с», «в целях», «подлежит», «возлагается»), "
        "нейтральный тон, чёткая структура, без оценок и эмоций. "
        "Примеры переписывания: «Сейчас делают ремонт» → «Осуществляется проведение "
        "ремонтных работ»; «Мы решили» → «Принято решение»."
    ),
    "casual": (
        "Разговорный. Признаки: простые конструкции, личные местоимения («я», «ты», «мы»), "
        "сокращения («короче», «ну», «вообще», «крч»), короткие фразы, имитация устной речи, "
        "неполные предложения. Без мата. "
        "Примеры переписывания: «Осуществляется ремонт» → «Короче, там ремонт делают»; "
        "«В соответствии с законодательством» → «По закону, короче»."
    ),
    "academic": (
        "Академический (научный). Признаки: терминология, пассивные конструкции "
        "(«было установлено», «рассматривается»), аргументация, ссылки на исследования, "
        "отстранённый тон, выводы и обобщения. "
        "Примеры переписывания: «Сейчас делают ремонт» → «Проведённые исследования "
        "показали, что ремонтные работы осуществляются»; «Мы заметили» → "
        "«В ходе наблюдений было зафиксировано»."
    ),
    "publicistic": (
        "Публицистический (новостной, газетный). Признаки: активные конструкции, "
        "оценки и интерпретации, ссылки на источники («как сообщает…», «по словам…»), "
        "риторические вопросы, живой тон, как в новостях или колонках. "
        "ВАЖНО: это ДРУГОЙ ЖАНР, не канцелярит с добавленными связками. "
        "Начни с зацепки (вопрос, яркое утверждение), перестрой текст вокруг угла подачи. "
        "Примеры: «Осуществляется ремонт» → «Как сообщает пресс-служба, ремонт наконец-то "
        "начался. Вот только что именно будут делать — вопрос открытый»."
    ),
    "artistic": (
        "Художественный. Признаки: образность, метафоры, эпитеты, детали, "
        "диалоги, авторский голос, эмоциональность, ритм прозы. "
        "Добавь 1–2 метафоры или сравнения, даже если в исходнике их не было. "
        "Примеры: «Осуществляется ремонт» → «Дом заживал: строители будто врачевали "
        "раны, нанесённые временем»."
    ),
}


MOJIBAKE_RE = re.compile(r"Ð[\x80-\xbf]|Ñ[\x80-\xbf]|â€|Ã[\x80-\xbf]|Ã©|Ã¨|Ã\xa0")


def is_mojibake(s: str) -> bool:
    if not s:
        return False

    return bool(MOJIBAKE_RE.search(s))


META_KEYWORDS = (
    "переписываю", "перерабатываю", "перефразирую", "перепишу",
    "сохраняю", "сохраняя", "сохранив", "передаю", "оставляю", "адаптирую",
    "уточняю", "планирую", "формулирую", "редактирую", "проверяю",
    "переформулирую", "выбираю", "трансформирую", "переработаю",
    "результат", "вот",
    "here is", "here's", "rewriting", "rewritten", "rewrite",
    "refining", "improving", "polishing", "enhancing",
    "adjusting", "preserving", "keeping", "editing", "revising",
    "planning", "formulating", "choosing", "adopting", "transforming",
    "clarifying", "restructuring", "adapting", "rewording",
)

LEADING_META_STAR_RE = re.compile(r"^\s*\*{1,3}([^*\n]{1,250})\*{1,3}\s*")
MARKDOWN_PAIR_RE = re.compile(r"\*{1,3}([^*\n]+?)\*{1,3}")


def strip_leading_meta_star(text: str) -> str:
    m = LEADING_META_STAR_RE.match(text)
    if m and any(kw in m.group(1).lower() for kw in META_KEYWORDS):
        return text[m.end():].lstrip()
    return text


def strip_leading_meta_plain(text: str) -> str:
    if not text:
        return text

    text_lower = text.lower()
    best_kw = None

    for kw in META_KEYWORDS:
        if text_lower.startswith(kw.lower()):
            if best_kw is None or len(kw) > len(best_kw):
                best_kw = kw

    if best_kw is None:
        return text

    after = text[len(best_kw):].lstrip(" \t\n:;,.-–—")

    if not after:
        return text

    for i, ch in enumerate(after):
        if ch.isupper():
            return after[i:]

    return text


def strip_markdown(text: str) -> str:
    return MARKDOWN_PAIR_RE.sub(r"\1", text).replace("*", "")


def strip_meta(text: str) -> str:
    if not text:
        return text

    t = text

    for _ in range(3):
        prev = t

        t = strip_leading_meta_star(t)
        t = strip_leading_meta_plain(t)

        if t == prev:
            break

    t = strip_markdown(t).strip()

    return t if t else text


def build_messages(source: str, target: str) -> list[dict]:
    examples = TEMPLATES[target]

    templates = "\n\n".join(
        f"Пример {i+1}:\n{ex}" for i, ex in enumerate(examples)
    )

    system = (
        "Ты — мастер стилизации. Твоя задача — ПОЛНОСТЬЮ ПЕРЕПИСАТЬ текст в новом стиле.\n\n"

        "## ГЛАВНЫЙ ПРИНЦИП\n"
        "Это НЕ редактура. Это ПОЛНАЯ СМЕНА СТИЛЯ. Представь, что ты — автор в целевом "
        "стиле. Ты прочитал исходник как заметку, отложил её и пишешь СВОЮ версию этого "
        "текста в нужном стиле с нуля. Структура предложений, порядок изложения, обороты, "
        "лексика — всё может и должно измениться. Сохраняются ТОЛЬКО факты, имена, числа, "
        "даты и общий смысл.\n\n"

        "## ЧТО МЕНЯТЬ (полностью, если требует стиль)\n"
        "- Лексику: синонимы, обороты, характерные для целевого стиля\n"
        "- Синтаксис: длина предложений, пассив ↔ актив, порядок слов\n"
        "- Структуру: начало, конец, порядок изложения\n"
        "- Тон: оценки, эмоции, обращения к читателю — добавить или убрать\n\n"

        "## ФОРМАТ ОТВЕТА\n"
        "- Только переписанный текст, ничего больше.\n"
        "- Никаких мета-комментариев: «Переписываю…», «Here is…», «Refining…», "
        "«Planning…», «Уточняю…», «Clarifying…», «Rewriting…», «Choosing…», "
        "«Formulating…», «Adopting…» — ЗАПРЕЩЕНО.\n"
        "- Начинай ответ с первого слова переписанного текста.\n"
        "- Без markdown-разметки, без кавычек вокруг ответа.\n\n"

        "## САМОПРОВЕРКА\n"
        "Перед ответом спроси себя: «Если показать исходник и результат рядом, "
        "скажут ли, что это РАЗНЫЕ СТИЛИ?» Если нет — перепиши сильнее.\n\n"

        "## ОГРАНИЧЕНИЯ\n"
        "- Не искажай факты, имена, числа, даты.\n"
        "- Стилевые добавки («как сообщает», «по словам», «стоит отметить») разрешены. "
        "Новая фактология — нет.\n"
        "- Длина ответа ≤ исходник + 50%.\n\n"

        f"## ЦЕЛЕВОЙ СТИЛЬ: {STYLE_NAMES_RU[target]}\n"
        f"{STYLE_DESC[target]}"
    )

    user = (
        f"Стиль: {STYLE_NAMES_RU[target]}.\n\n"
        f"Образцы этого стиля (только для калибровки — не копируй их дословно):\n{templates}\n\n"
        f"Текст для переписывания:\n{source}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def messages_to_prompt(messages: list[dict]) -> str:
    # API принимает одно поле "message", поэтому склеиваем system + user
    return "\n\n".join(m["content"] for m in messages)


def append_response(task: dict, response_text: str):
    record = {
        "source": task["source"],
        "source_style": task["source_style"],
        "target_style": task["target_style"],
        "target": response_text.strip(),
    }

    with open(RESPONSES_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_done() -> set:
    done = set()

    if RESPONSES_FILE.exists():
        with open(RESPONSES_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)

                    if is_mojibake(r.get("target", "")):
                        continue

                    done.add((r["source"], r["target_style"]))

                except json.JSONDecodeError:
                    continue

    return done


def send_chat_request(message: str, paths: list | None = None, retry: int = 0) -> str:
    """Отправляет запрос, опрашивает статус и возвращает текст ответа."""
    data = {
        "message": message,
        "model": MODEL,
    }

    handles = []
    files = []

    try:
        for path in paths or []:
            if path and os.path.isfile(path):
                handle = open(path, "rb")
                handles.append(handle)

                files.append(("files", (os.path.basename(path), handle)))

        response = requests.post(
            REQUEST_ENDPOINT,
            data=data,
            files=files or None,
            timeout=POLL_TIMEOUT,
        )

    finally:
        for handle in handles:
            handle.close()

    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")

    try:
        result = response.json()

    except ValueError:
        raise RuntimeError(f"bad server response: HTTP {response.status_code} {response.text[:300]}")

    if "ids" not in result:
        raise RuntimeError(f"no ids in response: {result}")

    ids = result["ids"]

    start = time.time()

    while True:
        if time.time() - start > POLL_TIMEOUT:
            raise RuntimeError("timeout while waiting for status")

        now = requests.get(f"{STATUS_ENDPOINT}/{ids}", timeout=30)
        now.raise_for_status()

        save = now.json()
        status = save.get("status")

        if status == "completed":
            return save.get("response", "") or ""

        elif status == "error":
            err = save.get("error", "")

            if isinstance(err, str) and err.startswith("HTTP 503") and retry < SERVER_RETRIES:
                time.sleep(POLL_INTERVAL * (retry + 1))

                return send_chat_request(message, paths, retry + 1)

            raise RuntimeError(f"{err}")

        elif status == "processing":
            time.sleep(POLL_INTERVAL)

        else:
            raise RuntimeError(f"unexpected status: {save}")


def call_api(messages: list[dict], max_retries: int = 3) -> str:
    prompt = messages_to_prompt(messages)

    last_error = None

    for attempt in range(max_retries):
        attempt_num = attempt + 1
        wait = 2 ** attempt * 3

        try:
            text = send_chat_request(prompt)

        except requests.exceptions.RequestException as e:
            last_error = f"request error ({type(e).__name__}): {str(e)[:300]}"

            print(f"  [attempt {attempt_num}/{max_retries}] {last_error}, waiting {wait}s")

            time.sleep(wait)

            continue

        except RuntimeError as e:
            last_error = str(e)[:300]

            print(f"  [attempt {attempt_num}/{max_retries}] API error: {last_error}, waiting {wait}s")

            time.sleep(wait)

            continue

        text = strip_meta(text.strip())

        if is_mojibake(text):
            print(f"  [attempt {attempt_num}/{max_retries}] mojibake detected, treating as failed")

            last_error = "mojibake in response"

            time.sleep(wait)

            continue

        if not text:
            print(f"  [attempt {attempt_num}/{max_retries}] empty response")

            last_error = "empty response"

            time.sleep(wait)

            continue

        return text

    raise RuntimeError(f"Failed after {max_retries} attempts. Last error: {last_error}")


def main():
    with open(TASKS_FILE, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]

    done = load_done()

    remaining = [t for t in tasks if (t["source"], t["target_style"]) not in done]

    print(f"Tasks total: {len(tasks)}, already done: {len(done)}, remaining: {len(remaining)}")

    skipped = 0
    failed = 0
    ok = 0

    for i, task in enumerate(tqdm(remaining, desc="API", unit="req")):
        messages = build_messages(task["source"], task["target_style"])

        try:
            target = call_api(messages)

        except RuntimeError as e:
            failed += 1

            print(f"[task {i}] FAILED: {e}")

            continue

        if not target or len(target.strip()) < 20:
            skipped += 1

            print(f"[task {i}] SKIPPED: empty or too short response (len={len(target) if target else 0})")

            continue

        append_response(task, target)

        ok += 1

        time.sleep(1.0)

    print()
    print(f"Summary: ok={ok}, skipped={skipped}, failed={failed}")


if __name__ == "__main__":
    main()
