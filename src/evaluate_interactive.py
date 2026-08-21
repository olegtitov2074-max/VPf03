"""
Интерактивная оценка произвольного промпта с циклом самосовершенствования.

Все метрики рассчитываются локально (без API-вызовов), поэтому скрипт работает быстро.

Метрики:
  - coverage: покрытие требований (keyword-matching)
  - llm_judge_score: эвристическая оценка качества ответа
  - info_density: информационная плотность
  - determinism: стабильность ответов (попарное сходство)

Использование:
  python src/evaluate_interactive.py
  python src/evaluate_interactive.py --temps 0.0 0.5 1.0 --repeats 3 --iterations 2
"""

import argparse
import hashlib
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

# Проверка API ключа
if PROXY_API_KEY:
    try:
        PROXY_API_KEY.encode("ascii")
    except UnicodeEncodeError:
        print("❌ PROXY_API_KEY содержит не-ASCII символы (кириллицу).")
        print("   Замените 'ваш_ключ_proxyapi' на реальный ключ в .env файле.")
        sys.exit(1)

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

def call_proxyapi(messages: list, temperature: float, max_tokens: int = 512) -> dict:
    """Отправляет запрос к ProxyAPI. Возвращает dict с content/elapsed/error."""
    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
        "User-Agent": "PromptEvaluator/1.0",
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
            PROXY_API_URL,
            headers=headers,
            json=payload,
            timeout=30,
            proxies={},
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        elapsed = round(time.monotonic() - start, 2)
        return {"content": content, "elapsed": elapsed, "error": None}
    except Exception as e:
        elapsed = round(time.monotonic() - start, 2)
        return {"content": None, "elapsed": elapsed, "error": str(e)}


def calc_coverage(response: str, prompt_text: str) -> float:
    """
    Покрытие требований промпта ответом (0.0–1.0).
    
    Локальная оценка: keyword-matching + эвристики.
    Извлекает ключевые слова из промпта и проверяет их присутствие в ответе.
    """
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

def call_judge(prompt_text: str, response: str) -> int | None:
    """
    Локальная оценка ответа (1–10) без API-вызовов.
    
    Эвристики:
    - Длина ответа
    - Наличие конкретики (числа, списки, шаги)
    - Наличие воды ("вообще", "в целом", "стоит отметить")
    - Структурированность (списки, абзацы)
    """
    if not response or not response.strip():
        return 3
    
    text = response.strip()
    score = 5  # базовый балл
    
    # Длина ответа
    word_count = len(text.split())
    if word_count >= 200:
        score += 2
    elif word_count >= 100:
        score += 1
    elif word_count < 30:
        score -= 2
    
    # Конкретика: числа, маркированные/нумерованные списки
    has_numbers = bool(re.search(r'\d+', text))
    has_list = bool(re.search(r'^\s*[-*•]\s+', text, re.MULTILINE))
    has_numbered = bool(re.search(r'^\s*\d+[.)]\s+', text, re.MULTILINE))
    has_steps = bool(re.search(r'(шаг|этап|пункт|раздел)\s*\d', text, re.IGNORECASE))
    
    if has_numbers:
        score += 1
    if has_list or has_numbered:
        score += 2
    if has_steps:
        score += 1
    
    # Структурированность
    paragraph_count = len([p for p in text.split('\n\n') if p.strip()])
    if paragraph_count >= 3:
        score += 1
    
    # Штраф за воду
    water_words = ['вообще', 'в целом', 'стоит отметить', 'следует отметить',
                   'можно сказать', 'бесспорно', 'очевидно', 'таким образом',
                   'в заключение', 'как известно', 'надеемся что']
    water_count = sum(1 for w in water_words if w in text.lower())
    score -= water_count
    
    # Штраф за слишком короткий ответ
    if word_count < 20:
        score -= 2
    
    # Ограничиваем диапазон
    return max(1, min(10, score))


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


# ─── Рекомендация по улучшению (локальная, без API) ──────────────

RECOMMENDATIONS = {
    "coverage": [
        "Добавьте в промпт конкретные критерии и ограничения для ответа, чтобы модель точно знала, что требуется.",
        "Уточните тему и формат ответа в начале промпта — это повысит покрытие требований.",
        "Добавьте чёткий список тем, которые должен охватить ответ, чтобы не упустить важные аспекты.",
    ],
    "info_density": [
        "Добавьте в промпт требование «без вступления и общих фраз, только по делу» для повышения плотности.",
        "Укажите в промпте «отвечайте кратко и по существу» — это уберёт воду из ответов.",
        "Добавьте ограничение на длину ответа (например, «не более 5 предложений») для повышения плотности.",
    ],
}


WEAK_METRIC_NAMES = {
    "coverage": "покрытие требований (ответ упускает часть требований промпта)",
    "info_density": "информационная плотность (много воды)",
}


def weakest_metric(metrics: dict) -> tuple:
    """
    Находит самую слабую метрику для рекомендации по улучшению.
    Возвращает (ключ, значение, человекочитаемое имя) или (None, None, ...).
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


def get_improvement_recommendation(prompt_text: str, metrics: dict,
                                    response_snippet: str = "") -> str:
    """
    Локальная рекомендация по улучшению промпта на основе слабых метрик.
    Без API-вызовов.
    """
    key, val, label = weakest_metric(metrics)
    if key is None:
        return "Метрики в порядке — промпт оптимален."
    
    options = RECOMMENDATIONS.get(key, ["Попробуйте уточнить промпт."])
    idx = int(hashlib.md5(prompt_text.encode()).hexdigest(), 16) % len(options)
    return options[idx]


# ─── Переписывание промпта (для цикла улучшения, локально) ───────

IMPROVEMENT_TEMPLATES = {
    "coverage": [
        " Отвечайте, охватывая все ключевые аспекты темы, без упущений.",
        " Включите в ответ практические рекомендации, конкретные примеры и чёткие шаги.",
        " Ответ должен содержать введение, основную часть и заключение по теме.",
    ],
    "info_density": [
        " Отвечайте кратко и по существу, без вступлений и общих фраз.",
        " Используйте структурированный формат: списки, нумерованные пункты, конкретные данные.",
        " Избегайте воды и повторов — только факты и практические советы.",
    ],
}


def generate_improvement(prompt_text: str, recommendation: str, metrics: dict) -> str:
    """
    Генерирует короткое дополнение к промпту локально (без API).
    """
    key, val, label = weakest_metric(metrics)
    templates = IMPROVEMENT_TEMPLATES.get(key, ["Уточните требования к ответу."])
    import hashlib
    idx = int(hashlib.md5(prompt_text.encode()).hexdigest(), 16) % len(templates)
    return templates[idx]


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