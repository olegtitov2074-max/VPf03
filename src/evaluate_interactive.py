"""
Интерактивная оценка произвольного промпта с циклом самосовершенствования.

Ключевые отличия от первой версии:
  1. format_conformance → **coverage** (покрытие требований):
     метрика реально измеряет, отвечает ли модель на ВСЕ требования промпта
     (извлекаются значимые слова/секции из промпта, проверяется их
     присутствие в ответе). Не насыщается «1.0 по умолчанию».
  2. Ужесточена рубрика LLM-судьи (используется весь диапазон 1–10,
     9–10 ставится только при практически идеальном ответе).
  3. Введены веса: judge 0.40, coverage 0.30, density 0.15, determinism 0.15.
  4. Рекомендация привязана к слабейшей метрике.
  5. Добавлен цикл самосовершенствования (--iterations N): скрипт сам
     переписывает промпт по рекомендации, переоценивает его и показывает
     разницу overall_score (delta).

Использование:
  python src/evaluate_interactive.py
  python src/evaluate_interactive.py --temps 0.0 0.5 1.0 --repeats 3 --iterations 2
"""

import argparse
import json
import os
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests
from dotenv import load_dotenv

# ─── Конфигурация ────────────────────────────────────────────────
load_dotenv()

PROXY_API_KEY = os.getenv("PROXY_API_KEY")
PROXY_API_URL = os.getenv(
    "PROXY_API_URL", "https://api.proxyapi.ru/openai/v1/chat/completions"
)
MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results" / "interactive"

DEFAULT_TEMPS = [0.0, 0.3, 0.7]
DEFAULT_REPEATS = 2

# Веса метрик в overall_score. Если метрика отсутствует (None),
# её вес перераспределяется на остальные пропорционально.
#
# determinism ИСКЛЮЧЁН из формулы — это отдельная метрика стабильности,
# которая оценивается самостоятельно, но не входит в overall_score.
# Причина: при улучшении промпта ответы становятся длиннее и вариативнее,
# что закономерно снижает determinism, даже если промпт стал лучше.

WEIGHTS = {
    "coverage": 0.40,
    "llm_judge_score": 0.45,
    "info_density": 0.15,
}

# Служебные слова, не являющиеся требованиями (для извлечения coverage)
STOPWORDS = {
    "должен", "должна", "должно", "должны", "будет", "будут", "быть",
    "нужно", "необходимо", "уточни", "уточните", "который", "которая",
    "которые", "которое", "чтобы", "пользователь", "пользователя",
    "является", "являются", "содержать", "содержит", "ответ", "ответь",
    "ответа", "ответе", "можно", "например", "требованиям", "такое",
    "такого", "такая", "такие", "создай", "создать", "разработай",
    "разработать", "подготовь", "подготовить", "объясню", "объясни",
    "объяснить", "проанализируй", "проанализировать", "выполни",
    "выполнить", "приведи", "привести", "реши", "решить", "переведи",
    "перевести", "укажи", "указать", "перечисли", "перечислить",
    "расскажи", "рассказать", "твой", "твоя", "твои", "свое", "свои",
    "каждая", "каждый", "другой", "другие", "проверь", "проверять",
    "should", "would", "could", "with", "that", "this", "these", "those",
    "list", "provide", "create", "make", "need", "please", "must",
    "have", "from", "what", "when", "which", "where", "write", "give",
}


# ─── Ввод промпта ────────────────────────────────────────────────

def read_prompt_from_file(path: str) -> str:
    """Читает промпт из файла (надёжно для кириллицы на Windows)."""
    p = Path(path)
    if not p.exists():
        print(f"[Ошибка] Файл не найден: {path}")
        sys.exit(1)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        print("❌ Пустой промпт в файле. Завершение.")
        sys.exit(1)
    return text


def read_prompt_from_terminal() -> str:
    """Считывает многострочный ввод промпта до строки '---'."""
    # Корректная работа с кириллицей в stdin на Windows
    if hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 60)
    print("📝 Введите текст промпта.")
    print("   Многострочный ввод. Для завершения введите строку '---'")
    print("=" * 60)

    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "---":
            break
        lines.append(line)

    prompt_text = "\n".join(lines).strip()
    if not prompt_text:
        print("❌ Пустой промпт. Завершение.")
        sys.exit(1)
    return prompt_text


# ─── Запрос к ProxyAPI ───────────────────────────────────────────

def call_proxyapi(messages: list, temperature: float, max_tokens: int = 2048) -> dict:
    """Отправляет запрос к ProxyAPI. Возвращает dict с content/elapsed/error."""
    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    start = time.monotonic()
    try:
        response = requests.post(
            PROXY_API_URL, headers=headers, json=payload, timeout=120
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        elapsed = round(time.monotonic() - start, 2)
        return {"content": content, "elapsed": elapsed, "error": None}
    except Exception as e:
        elapsed = round(time.monotonic() - start, 2)
        return {"content": None, "elapsed": elapsed, "error": str(e)}


# ─── Метрика 1: Coverage (покрытие требований) ───────────────────

COVERAGE_SYSTEM = (
    "Ты — эксперт-оценщик. Твоя задача — проверить, покрывает ли ответ LLM "
    "все требования и условия промпта. Верни ТОЛЬКО число от 0.0 до 1.0 "
    "(доля покрытых требований), без пояснений. "
    "1.0 — все требования покрыты полностью, 0.5 — половина, 0.0 — ничего."
)

COVERAGE_USER = """Промпт:
---
{prompt}
---

Ответ LLM:
---
{response}
---

Проанализируй: покрывает ли ответ ВСЕ существенные требования промпта
(не инструкции, а именно содержательные требования — данные, условия, ограничения)?
Игнорируй инструкции вроде «укажи», «перечисли» — они не являются требованиями.
Верни только число от 0.0 до 1.0:"""


def calc_coverage(response: str, prompt_text: str) -> float:
    """
    Покрытие требований промпта ответом (0.0–1.0).

    Использует LLM для семантической оценки: модель проверяет, покрывает ли
    ответ все содержательные требования промпта (данные, условия, ограничения),
    игнорируя инструкционные слова.

    Fallback (без API-ключа): keyword-matching + штраф за длину.
    """
    # Fallback: keyword-matching при отсутствии API
    if not PROXY_API_KEY:
        return _calc_coverage_keyword(response, prompt_text)

    user_content = COVERAGE_USER.format(
        prompt=prompt_text[:2000], response=response[:3000]
    )
    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": COVERAGE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 10,
    }

    try:
        resp = requests.post(PROXY_API_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        match = re.search(r"([0-9]*\.?[0-9]+)", content)
        if match:
            val = float(match.group(1))
            return round(max(0.0, min(1.0, val)), 2)
        return _calc_coverage_keyword(response, prompt_text)
    except Exception:
        return _calc_coverage_keyword(response, prompt_text)


def _calc_coverage_keyword(response: str, prompt_text: str) -> float:
    """
    Fallback coverage: keyword-matching + штраф за длину.
    Используется только при отсутствии API-ключа.
    """
    requirements = _extract_requirements(prompt_text)
    response_lower = response.lower()

    if requirements:
        covered = 0
        for req in requirements:
            words = [w for w in re.findall(r"[а-яёa-z]+", req.lower()) if len(w) >= 4]
            if len(words) >= 2:
                keywords = words[:4]
                if sum(1 for kw in keywords if kw in response_lower) >= 2:
                    covered += 1
                elif any(kw in response_lower for kw in keywords):
                    covered += 0.5
            else:
                if words and words[0] in response_lower:
                    covered += 1
        keyword_coverage = covered / len(requirements)
    else:
        keyword_coverage = 1.0

    # Штраф за короткий ответ
    prompt_len = len(prompt_text.strip())
    response_len = len(response.strip())
    min_expected = prompt_len * 1.5
    if response_len >= min_expected:
        length_factor = 1.0
    elif response_len >= prompt_len * 0.5:
        length_factor = round(
            (response_len - prompt_len * 0.5) / (min_expected - prompt_len * 0.5), 2
        )
        length_factor = max(0.0, min(1.0, length_factor))
    else:
        length_factor = 0.0

    return round(keyword_coverage * length_factor, 2)


def _extract_requirements(prompt_text: str) -> list:
    """Извлекает требования из промпта (fallback для keyword-matching)."""
    numbered = re.findall(
        r"(?:^|\n)\s*\d+[.)]\s*(.+?)(?=\n\s*\d+[.)]|\Z)",
        prompt_text, re.DOTALL,
    )
    if len(numbered) >= 2:
        return [n.strip().rstrip(",;.") for n in numbered if n.strip()]

    words = re.findall(r"[а-яё]{5,}|[a-z]{4,}", prompt_text.lower())
    significant = []
    seen = set()
    for w in words:
        w = w.strip()
        if w in STOPWORDS or w in seen:
            continue
        seen.add(w)
        significant.append(w)
        if len(significant) >= 24:
            break
    return significant


# ─── Метрика: Детерминизм ────────────────────────────────────────

def calc_determinism(responses: list) -> float | None:
    """Среднее попарное сходство ответов (SequenceMatcher)."""
    if len(responses) < 2:
        return None
    ratios = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            ratios.append(SequenceMatcher(None, responses[i], responses[j]).ratio())
    return round(sum(ratios) / len(ratios), 2)


# ─── Метрика: LLM-as-a-judge ─────────────────────────────────────

JUDGE_SYSTEM = (
    "Ты — эксперт-оценщик ответов LLM. Оценивай честно по шкале 1–10, "
    "используя весь диапазон: 5 — средний ответ (частично покрывает задачу), "
    "7 — хороший (покрывает большую часть, но есть пробелы), "
    "8 — очень хороший, 9–10 — только за безупречный, полный и лаконичный ответ, "
    "3–4 — ответ слабый, с серьёзными упущениями, "
    "1–2 — ответ почти не соответствует задаче. "
    "Ответь ТОЛЬКО числом от 1 до 10."
)

JUDGE_USER = """Оцени ответ LLM на основе промпта. Критерии (1 — плохо, 10 — отлично):

1. Покрытие требований: ответ отвечает на ВСЕ пункты и ограничения промпта. За каждое упущенное требование БЕЗ НЕОБХОДИМОСТИ СНИЖАЙ БАЛЛ.
2. Точность: факты, расчёты и данные корректны, нет галлюцинаций.
3. Конкретность: ответ содержит конкретные действия, шаги, числа, примеры, а не общие рассуждения.
4. Лаконичность: без воды, повторов и «мусорных» фраз.

Промпт:
---
{prompt}
---

Ответ LLM:
---
{response}
---

Итоговый балл от 1 до 10, строго (только число):"""


def call_judge(prompt_text: str, response: str) -> int | None:
    """Оценка ответа LLM-судьёй (t=0). Возвращает 1–10 или None."""
    if not PROXY_API_KEY:
        return None

    user_content = JUDGE_USER.format(
        prompt=prompt_text[:2000], response=response[:3000]
    )
    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 10,
    }

    try:
        resp = requests.post(PROXY_API_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        match = re.search(r"\b([1-9]|10)\b", content)
        return int(match.group(1)) if match else None
    except Exception:
        return None


# ─── Метрика: Информационная плотность ───────────────────────────

def calc_info_density(response: str) -> float:
    """Доля содержательного текста после удаления «шума» (0.0–1.0)."""
    if not response or not response.strip():
        return 0.0

    original_len = len(response)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", response, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+[.)]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

    cleaned_len = len(cleaned.strip())
    return round(cleaned_len / original_len, 2) if original_len else 0.0


# ─── Сводный балл с весами ───────────────────────────────────────

def calc_overall(coverage: float, determinism: float | None,
                 judge: int | None, density: float) -> float:
    """
    Взвешенное среднее доступных метрик, нормированных к 10.
    Недоступные метрики исключаются, веса перераспределяются.

    determinism НЕ входит в overall_score (см. комментарий к WEIGHTS).
    Параметр сохранён для совместимости сигнатуры.
    """
    weights = dict(WEIGHTS)
    values = {
        "coverage": coverage * 10,
        "info_density": density * 10,
    }
    if judge is not None:
        values["llm_judge_score"] = float(judge)
    else:
        weights.pop("llm_judge_score", None)

    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0

    weighted_sum = sum(values[k] * weights[k] for k in weights if k in values)
    return round(weighted_sum / total_weight, 1)


# ─── Рекомендация по улучшению ───────────────────────────────────

WEAK_METRIC_NAMES = {
    "coverage": "покрытие требований (ответ упускает часть требований промпта)",
    "info_density": "информационная плотность (много воды)",
}


def weakest_metric(metrics: dict) -> tuple:
    """
    Находит самую слабую метрику для рекомендации по улучшению.

    determinism и llm_judge_score исключены:
      — determinism не должен быть целью улучшения (он падает при
        добавлении содержательности, что нормально);
      — judge — следствие, а не первопричина.

    Рекомендация строится только на coverage и info_density.
    Возвращает (ключ, значение, человекочитаемое имя).
    """
    candidates = []
    for key, label in WEAK_METRIC_NAMES.items():
        v = metrics.get(key)
        if v is not None:
            candidates.append((key, v, label))

    if not candidates:
        return None, None, "не определена"
    key, val, label = min(candidates, key=lambda x: x[1])
    return key, val, label


IMPROVE_SYSTEM = (
    "Ты — эксперт по промпт-инжинирингу. Даёшь ТОЛЬКО одну короткую "
    "конкретную рекомендацию (1 предложение), которая исправит слабую "
    "метрику. Без преамбул и нумерации."
)

IMPROVE_USER = """Промпт:
---
{prompt}
---

Ответ LLM (первые 500 символов):
---
{response_snippet}
---

Слабое место: {weakest_label} (= {weakest_value})
Метрики: coverage={coverage}, determinism={determinism}, judge={judge}, info_density={density}.

Дай ОДНУ конкретную рекомендацию (1 предложение) на русском языке,
что добавить/убрать/изменить в промпте, чтобы исправить слабую метрику.
Рекомендация должна относиться к теме промпта, а не быть общей:"""


def get_improvement_recommendation(prompt_text: str, metrics: dict,
                                   response_snippet: str = "") -> str:
    """Запрашивает одну конкретную рекомендацию, привязанную к слабой метрике."""
    if not PROXY_API_KEY:
        return "Добавьте PROXY_API_KEY в .env, чтобы получить рекомендацию."

    key, val, label = weakest_metric(metrics)
    det = f"{metrics['determinism']:.2f}" if metrics.get("determinism") is not None else "N/A"
    judge = metrics.get("llm_judge_score", "N/A")

    user_content = IMPROVE_USER.format(
        prompt=prompt_text[:2000],
        response_snippet=response_snippet[:500],
        weakest_label=label,
        weakest_value=val,
        coverage=metrics.get("coverage"),
        determinism=det,
        judge=judge,
        density=metrics.get("info_density"),
    )

    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": IMPROVE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 150,
    }

    try:
        resp = requests.post(PROXY_API_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Не удалось получить рекомендацию: {e}"


# ─── Переписывание промпта (для цикла улучшения) ─────────────────

REWRITE_SYSTEM = (
    "Ты — эксперт по промпт-инжинирингу. Твоя задача — сгенерировать "
    "ТОЛЬКО короткое дополнение (1–2 предложения) к промпту, которое исправит "
    "указанное слабое место. НЕ переписывай промпт целиком и НЕ меняй его тему. "
    "Верни только текст дополнения, без объяснений и без кавычек."
)

REWRITE_USER = """Исходный промпт (тема — НЕ меняй):
---
{prompt}
---

Слабое место: {label} (значение {value})
Рекомендация: {recommendation}

Сгенерируй 1–2 предложения, которые нужно ДОБАВИТЬ к этому промпту,
чтобы исправить слабое место (соответствуя рекомендации и теме промпта).
Верни только текст дополнения:"""


def generate_improvement(prompt_text: str, recommendation: str, metrics: dict) -> str:
    """
    Генерирует короткое дополнение (1–2 предложения) к промпту,
    исправляющее слабое место. Возвращает текст дополнения
    (пустую строку при ошибке).
    """
    if not PROXY_API_KEY:
        return ""

    key, val, label = weakest_metric(metrics)
    user_content = REWRITE_USER.format(
        prompt=prompt_text[:2000],
        label=label,
        value=val,
        recommendation=recommendation,
    )

    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 300,
    }

    try:
        resp = requests.post(PROXY_API_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip().strip('"')
    except Exception:
        return ""


# ─── Прогон промпта ──────────────────────────────────────────────

def run_prompt_evaluation(prompt_text: str, temps: list, repeats: int) -> list:
    """
    Прогоняет промпт при заданных температурах и считает метрики.
    Возвращает список оценок по каждой температуре.
    """
    messages = [{"role": "user", "content": prompt_text}]
    evaluations = []
    total = len(temps) * repeats
    done = 0

    for temp in temps:
        print(f"\n{'─' * 50}")
        print(f"🌡  Температура: {temp}")
        print(f"{'─' * 50}")

        responses = []
        for rep in range(1, repeats + 1):
            done += 1
            print(f"  [{done}/{total}] Повтор {rep}/{repeats} ...", end=" ", flush=True)

            if not PROXY_API_KEY:
                result = {"content": "[mock] Нет PROXY_API_KEY.", "elapsed": 0.0,
                          "error": "NO_API_KEY"}
            else:
                result = call_proxyapi(messages, temp)

            if result["error"]:
                print(f"❌ {result['error']} ({result['elapsed']}с)")
            else:
                print(f"✅ ({result['elapsed']}с, {len(result['content'])} симв.)")
            responses.append(result)

        valid = [r["content"] for r in responses if r["content"] and not r["error"]]
        if not valid:
            print("  ⚠️  Все запросы завершились ошибкой — пропуск температуры.")
            evaluations.append({"temperature": temp, "metrics": None, "error": "failed"})
            continue

        primary = valid[0]
        print(f"  🎯 coverage:          ...", end=" ", flush=True)
        coverage = calc_coverage(primary, prompt_text)
        print(f"{coverage:.2f}")

        determinism = calc_determinism(valid)
        if determinism is not None:
            print(f"  🔒 determinism:        {determinism:.2f}")

        print(f"  ⚖️  llm_judge:          ...", end=" ", flush=True)
        judge = call_judge(prompt_text, primary)
        print(f"{judge}/10" if judge is not None else "N/A")

        density = calc_info_density(primary)
        print(f"  📦 info_density:       {density:.2f}")

        overall = calc_overall(coverage, determinism, judge, density)
        print(f"  ⭐ overall_score:      {overall}/10")

        evaluations.append({
            "temperature": temp,
            "metrics": {
                "coverage": coverage,
                "determinism": determinism,
                "llm_judge_score": judge,
                "info_density": density,
                "overall_score": overall,
            },
            "primary_response": primary,
            "error": None,
        })

    return evaluations


# ─── Вывод результатов ───────────────────────────────────────────

def print_results(evaluations: list, prompt_text: str) -> dict:
    """Печатает таблицу метрик и возвращает лучшие метрики + температуру."""
    valid = [e for e in evaluations if e["metrics"] is not None]
    if not valid:
        print("\n❌ Нет успешных результатов.")
        return None, None

    print(f"\n{'=' * 72}")
    print("📊 Результаты оценки промпта")
    print(f"{'=' * 72}")
    header = (
        f"{'Temp':>5} {'Cover':>7} {'Детерм':>7} {'Judge':>6} "
        f"{'Плотн':>7} {'Overall':>9}"
    )
    print(header)
    print("-" * 72)
    for e in valid:
        m = e["metrics"]
        det = f"{m['determinism']:.2f}" if m["determinism"] is not None else "  N/A"
        judge = f"{m['llm_judge_score']}" if m["llm_judge_score"] is not None else "  N/A"
        print(
            f"{e['temperature']:>5.1f} {m['coverage']:>7.2f} {det:>7} {judge:>6} "
            f"{m['info_density']:>7.2f} {m['overall_score']:>8.1f}/10"
        )
    print(f"{'=' * 72}")

    best = max(valid, key=lambda e: e["metrics"]["overall_score"])
    return best["metrics"], best["temperature"]


def print_recommendation(prompt_text: str, best_metrics: dict, best_temp: float,
                         response_snippet: str = "") -> str:
    """Печатает рекомендации. Возвращает текст рекомендации."""
    print(f"\n⭐ overall_score: {best_metrics['overall_score']}/10 при t={best_temp}")
    print(f"📌 Рекомендация по температуре: {best_temp}")

    recommendation = get_improvement_recommendation(
        prompt_text, best_metrics, response_snippet
    )
    print(f"📌 Рекомендация по улучшению: {recommendation}")
    return recommendation


# ─── Цикл самосовершенствования ─────────────────────────────────

def improvement_loop(prompt_text: str, best_metrics: dict, best_temp: float,
                     best_response: str, args, iterations: int) -> None:
    """
    Итеративно: получает рекомендацию → переписывает промпт →
    переоценивает на лучшей температуре → показывает delta.
    """
    if not PROXY_API_KEY:
        return

    print(f"\n{'=' * 72}")
    print(f"🔄 Цикл самосовершенствования ({iterations} итерац.)")
    print(f"{'=' * 72}")

    current_prompt = prompt_text
    current_metrics = best_metrics
    current_overall = best_metrics["overall_score"]
    current_response = best_response

    for i in range(1, iterations + 1):
        print(f"\n{'─' * 70}")
        print(f"Итерация {i}/{iterations}")
        print(f"{'─' * 70}")

        # 1. Рекомендация (с фрагментом текущего ответа)
        recommendation = get_improvement_recommendation(
            current_prompt, current_metrics, current_response
        )
        print(f"Рекомендация: {recommendation}")

        # 2. Генерируем дополнение к промпту (тема сохраняется)
        improvement = generate_improvement(
            current_prompt, recommendation, current_metrics
        )
        if not improvement:
            print("⚠️  Не удалось сгенерировать дополнение — пропуск итерации.")
            break

        new_prompt = current_prompt.rstrip() + "\n\n" + improvement
        print(f"\n📝 Дополнение к промпту:")
        print(f"   + {improvement}")
        print(f"\n📝 Полный улучшенный промпт ({len(new_prompt)} симв.):")
        print(new_prompt)

        # 3. Переоценка на лучшей температуре
        evals = run_prompt_evaluation(new_prompt, [best_temp], args.repeats)
        new_best = max(
            [e for e in evals if e["metrics"] is not None],
            key=lambda e: e["metrics"]["overall_score"],
            default=None,
        )
        if new_best is None:
            print("⚠️  Не удалось оценить улучшенный промпт.")
            break

        new_overall = new_best["metrics"]["overall_score"]
        delta = new_overall - current_overall

        # 4. Результат итерации
        arrow = "⬆" if delta > 0.05 else ("⬇" if delta < -0.05 else "→")
        print(f"\nРезультат итерации: overall {current_overall} → {new_overall} "
              f"({delta:+.1f}) {arrow}")

        if delta <= 0:
            print("Улучшений нет — останавливаем цикл, промпт близок к локальному оптимуму.")
            break

        # 5. Сохраняем для следующей итерации
        current_prompt = new_prompt
        current_metrics = new_best["metrics"]
        current_overall = new_overall
        current_response = new_best.get("primary_response", "")

    # Сохраняем финальный промпт
    final_path = RESULTS_DIR / "improved_prompt.txt"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(current_prompt, encoding="utf-8")
    print(f"\n📁 Финальный улучшенный промпт сохранён: "
          f"{final_path.relative_to(BASE_DIR)}")


# ─── Сохранение результата ───────────────────────────────────────

def save_result(prompt_text: str, evaluations: list) -> Path:
    """Сохраняет результат интерактивной оценки в JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filepath = RESULTS_DIR / f"eval_{timestamp}.json"

    output = {
        "timestamp": timestamp,
        "model": MODEL,
        "prompt": prompt_text,
        "evaluations": [
            {
                "temperature": e["temperature"],
                "metrics": e["metrics"],
                "error": e.get("error"),
            }
            for e in evaluations
        ],
    }
    filepath.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return filepath


# ─── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Интерактивная оценка промпта с циклом самосовершенствования"
    )
    parser.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=DEFAULT_TEMPS,
        help=f"Температуры (по умолчанию: {DEFAULT_TEMPS})",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Повторов при каждой температуре (по умолчанию: {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Число итераций самосовершенствования (по умолчанию: 0 — выкл.)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Читать промпт из файла (рекомендуется для кириллицы на Windows)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("🔬 Интерактивная оценка промпта (v2)")
    print(f"   Модель: {MODEL}")
    print(f"   Температуры: {args.temps}, повторов: {args.repeats}")
    print(f"   Итераций улучшения: {args.iterations}")
    print("=" * 60)

    if not PROXY_API_KEY:
        print("⚠️  PROXY_API_KEY не найден — будет запущен mock-режим.")

    if args.file:
        prompt_text = read_prompt_from_file(args.file)
    else:
        prompt_text = read_prompt_from_terminal()
    print(f"\n✅ Промпт принят ({len(prompt_text)} символов)")

    evaluations = run_prompt_evaluation(prompt_text, args.temps, args.repeats)
    best_metrics, best_temp = print_results(evaluations, prompt_text)

    if best_metrics is None:
        sys.exit(1)

    # Находим лучший ответ для передачи в рекомендации
    valid = [e for e in evaluations if e["metrics"] is not None]
    best_entry = max(valid, key=lambda e: e["metrics"]["overall_score"])
    best_response = best_entry.get("primary_response", "")

    print_recommendation(prompt_text, best_metrics, best_temp, best_response)

    if args.iterations > 0:
        improvement_loop(
            prompt_text, best_metrics, best_temp, best_response, args, args.iterations
        )

    filepath = save_result(prompt_text, evaluations)
    print(f"\n📁 Результат сохранён: {filepath.relative_to(BASE_DIR)}")
    print("=" * 60)
    print("✅ Оценка завершена!")
    print("=" * 60)


if __name__ == "__main__":
    main()