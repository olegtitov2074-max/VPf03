"""
Модуль оценки качества промптов по результатам тестов.

Анализирует результаты из results/tests/ и вычисляет метрики:
  1. format_conformance  — соответствие ответа требуемому формату (0.0–1.0)
  2. determinism         — стабильность ответа при повторах (0.0–1.0, N/A если 1 повтор)
  3. llm_judge_score     — оценка LLM-судьи по рубрике 1–10
  4. info_density        — информационная плотность ответа (0.0–1.0)
  5. overall_score       — сводный балл 1–10

Результат сохраняется в results/tests/evaluation.json и evaluation.md.

Использование:
  python src/evaluate_prompts.py                  # полная оценка с LLM-судьёй
  python src/evaluate_prompts.py --no-judge       # только локальные метрики
  python src/evaluate_prompts.py --prompt-ids 1 5 # только выбранные промпты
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
PROMPTS_JSON = BASE_DIR / "prompts.json"
TESTS_DIR = BASE_DIR / "results" / "tests"


# ─── Загрузка данных ─────────────────────────────────────────────

def load_prompts_map(path: Path) -> dict:
    """Загружает промпты из JSON и возвращает словарь {id: prompt}."""
    if not path.exists():
        print(f"[Ошибка] Файл промптов не найден: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {p["id"]: p for p in data.get("prompts", [])}


def load_test_results(tests_dir: Path) -> list:
    """Загружает все файлы результатов из results/tests/ (кроме summary*.json)."""
    if not tests_dir.exists():
        print(f"[Ошибка] Папка результатов не найдена: {tests_dir}")
        print("Сначала запустите: python src/run_prompts_test.py")
        sys.exit(1)

    results = []
    for f in sorted(tests_dir.glob("p*_t*_r*.json")):
        with open(f, "r", encoding="utf-8") as fh:
            results.append(json.load(fh))

    if not results:
        print(f"[Ошибка] В {tests_dir} не найдено файлов результатов (p*_t*_r*.json)")
        print("Сначала запустите: python src/run_prompts_test.py")
        sys.exit(1)

    print(f"📥 Загружено результатов: {len(results)} из {tests_dir.name}/")
    return results


def group_results(results: list) -> dict:
    """
    Группирует результаты по (prompt_id, temperature).
    Возвращает {(prompt_id, temperature): [result, ...]}.
    """
    groups = {}
    for r in results:
        if r.get("error"):
            continue
        key = (r["prompt_id"], r["temperature"])
        groups.setdefault(key, []).append(r)
    return groups


# ─── Метрика 1: Формат-конформность ──────────────────────────────

def extract_format_sections(format_text: str) -> list:
    """
    Извлекает ожидаемые разделы из поля format промпта.
    Например: "1) Общую оценку текста, 2) Анализ стиля..." →
    ["Общую оценку текста", "Анализ стиля", ...]
    """
    # Ищем паттерн: цифра) текст до следующей цифры) или конца
    parts = re.split(r"\d+\)\s*", format_text)
    sections = [p.strip().rstrip(",") for p in parts if p.strip()]
    return sections


def calc_format_conformance(response: str, format_text: str) -> float:
    """
    Проверяет наличие ожидаемых разделов в ответе.

    Возвращает долю найденных разделов (0.0–1.0).
    Поиск ведётся по ключевым словам из каждого раздела.
    """
    sections = extract_format_sections(format_text)
    if not sections:
        return 1.0  # Формат не задан — нечего проверять

    response_lower = response.lower()
    found = 0
    for section in sections:
        # Берём 2-3 ключевых слова из названия раздела
        words = [w for w in re.findall(r"[а-яёa-z]+", section.lower()) if len(w) > 3]
        keywords = words[:3] if words else [section.lower()[:10]]
        if any(kw in response_lower for kw in keywords):
            found += 1

    return round(found / len(sections), 2)


# ─── Метрика 2: Детерминизм ──────────────────────────────────────

def calc_determinism(responses: list) -> float | None:
    """
    Вычисляет среднее попарное сходство ответов при повторах.

    Использует SequenceMatcher (отношение совпадающих последовательностей).
    Возвращает 0.0–1.0 или None, если только один ответ (нечего сравнивать).
    """
    if len(responses) < 2:
        return None

    ratios = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            ratio = SequenceMatcher(None, responses[i], responses[j]).ratio()
            ratios.append(ratio)

    return round(sum(ratios) / len(ratios), 2)


# ─── Метрика 3: LLM-as-a-judge ───────────────────────────────────

JUDGE_SYSTEM = (
    "Ты — строгий эксперт-оценщик ответов LLM. "
    "Твоя задача — оценить качество ответа по рубрике и выставить балл от 1 до 10. "
    "Ответь ТОЛЬКО числом от 1 до 10, без пояснений."
)

JUDGE_RUBRIC = """Оцени ответ LLM по следующим критериям (1 — плохо, 10 — отлично):

1. Полнота: ответ покрывает все запрошенные разделы и аспекты задачи.
2. Следование формату: ответ содержит все требуемые разделы в понятной структуре.
3. Точность и релевантность: ответ корректен, не содержит галлюцинаций или воды.
4. Лаконичность: ответ чёткий, без избыточных повторов и пустой болтовни.

Задача промпта: {question}
Требуемый формат: {format}
Входные данные: {test_input}

Ответ LLM для оценки:
---
{response}
---

Выстави итоговый балл от 1 до 10 (только число):"""


def call_judge(prompt: dict, response: str) -> int | None:
    """Отправляет ответ на оценку LLM-судье через ProxyAPI (t=0)."""
    if not PROXY_API_KEY:
        return None

    user_content = JUDGE_RUBRIC.format(
        question=prompt["question"],
        format=prompt["format"],
        test_input=prompt["test_input"],
        response=response,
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
        # Извлекаем число из ответа
        match = re.search(r"\b([1-9]|10)\b", content)
        if match:
            return int(match.group(1))
        return None
    except Exception:
        return None


# ─── Метрика 4: Информационная плотность ─────────────────────────

def calc_info_density(response: str) -> float:
    """
    Аппроксимирует информационную плотность ответа.

    Удаляет "шум": пустые строки, избыточные пробелы, маркеры списков,
    повторяющиеся разделители. Считает долю "содержательного" текста.

    Возвращает 0.0–1.0.
    """
    if not response or not response.strip():
        return 0.0

    original_len = len(response)

    # Удаляем маркеры списков (-, *, •, 1., 2. и т.д.)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", response, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+[.)]\s+", "", cleaned, flags=re.MULTILINE)

    # Схлопываем множественные пустые строки и пробелы
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

    cleaned_len = len(cleaned.strip())
    if original_len == 0:
        return 0.0

    return round(cleaned_len / original_len, 2)


# ─── Сводный балл ────────────────────────────────────────────────

def calc_overall(conformance: float, determinism: float | None,
                 judge: int | None, density: float) -> float:
    """
    Вычисляет сводный балл 1–10 как среднее нормированных метрик.
    None-метрики исключаются из расчёта.
    """
    scores = [
        conformance * 10,   # 0.0–1.0 → 0–10
        density * 10,       # 0.0–1.0 → 0–10
    ]
    if determinism is not None:
        scores.append(determinism * 10)
    if judge is not None:
        scores.append(float(judge))

    return round(sum(scores) / len(scores), 1)


# ─── Основная логика ────────────────────────────────────────────

def evaluate(prompts_map: dict, groups: dict, use_judge: bool) -> list:
    """Вычисляет метрики для всех групп результатов."""
    evaluations = []
    total = len(groups)
    done = 0

    for (prompt_id, temperature), results in sorted(groups.items()):
        done += 1
        prompt = prompts_map.get(prompt_id, {})
        name = prompt.get("name", f"#{prompt_id}")

        print(f"\n  [{done}/{total}] #{prompt_id} «{name}» t={temperature}")

        # Берём первый ответ как представитель (при повторах — все для детерминизма)
        responses = [r["response"] for r in results if r.get("response")]
        primary = responses[0] if responses else ""

        # Метрика 1: Формат-конформность
        conformance = calc_format_conformance(primary, prompt.get("format", ""))
        print(f"    format_conformance: {conformance:.2f}")

        # Метрика 2: Детерминизм
        determinism = calc_determinism(responses)
        if determinism is not None:
            print(f"    determinism:        {determinism:.2f}")
        else:
            print(f"    determinism:        N/A (нужен >1 повтор)")

        # Метрика 3: LLM-as-a-judge
        judge = None
        if use_judge:
            print(f"    llm_judge:          ...", end=" ", flush=True)
            judge = call_judge(prompt, primary)
            if judge is not None:
                print(f"{judge}/10")
            else:
                print(f"N/A")

        # Метрика 4: Информационная плотность
        density = calc_info_density(primary)
        print(f"    info_density:       {density:.2f}")

        # Сводный балл
        overall = calc_overall(conformance, determinism, judge, density)
        print(f"    ── overall:         {overall}/10")

        evaluations.append({
            "prompt_id": prompt_id,
            "prompt_name": name,
            "temperature": temperature,
            "repeats": len(results),
            "metrics": {
                "format_conformance": conformance,
                "determinism": determinism,
                "llm_judge_score": judge,
                "info_density": density,
                "overall_score": overall,
            },
        })

    return evaluations


def save_evaluation_json(evaluations: list, path: Path) -> None:
    """Сохраняет результаты оценки в JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(evaluations, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_evaluation_md(evaluations: list, path: Path) -> None:
    """Сохраняет результаты оценки в Markdown-таблицу."""
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Оценка качества промптов",
        "",
        f"Модель: `{MODEL}`",
        "",
        "## Сводная таблица",
        "",
        "| # | Промпт | Temp | Формат | Детерм. | Judge | Плотн. | Overall |",
        "|---|--------|------|--------|---------|-------|--------|---------|",
    ]

    for e in evaluations:
        m = e["metrics"]
        det = f"{m['determinism']:.2f}" if m["determinism"] is not None else "N/A"
        judge = f"{m['llm_judge_score']}/10" if m["llm_judge_score"] is not None else "N/A"
        lines.append(
            f"| {e['prompt_id']} | {e['prompt_name']} | {e['temperature']} "
            f"| {m['format_conformance']:.2f} | {det} | {judge} "
            f"| {m['info_density']:.2f} | **{m['overall_score']}/10** |"
        )

    lines.append("")
    lines.append("## Описание метрик")
    lines.append("")
    lines.append("| Метрика | Диапазон | Описание |")
    lines.append("|---------|----------|----------|")
    lines.append("| **format_conformance** | 0.0–1.0 | Доля найденных обязательных разделов из формата промпта |")
    lines.append("| **determinism** | 0.0–1.0 | Среднее сходство ответов при повторах (SequenceMatcher). N/A при 1 повторе |")
    lines.append("| **llm_judge_score** | 1–10 | Оценка LLM-судьи по рубрике: полнота, формат, точность, лаконичность |")
    lines.append("| **info_density** | 0.0–1.0 | Доля содержательного текста после удаления шума (маркеры, пустые строки) |")
    lines.append("| **overall_score** | 1–10 | Среднее нормированных значений доступных метрик |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def print_eval_table(evaluations: list) -> None:
    """Выводит сводную таблицу оценки в консоль."""
    print(f"\n{'=' * 90}")
    print("Результаты оценки качества промптов")
    print(f"{'=' * 90}")
    header = (
        f"{'#':>2} {'Промпт':<26} {'Temp':>5} {'Формат':>7} "
        f"{'Детерм':>7} {'Judge':>6} {'Плотн':>7} {'Overall':>8}"
    )
    print(header)
    print("-" * 90)
    for e in evaluations:
        m = e["metrics"]
        det = f"{m['determinism']:.2f}" if m["determinism"] is not None else "  N/A"
        judge = f"{m['llm_judge_score']}" if m["llm_judge_score"] is not None else "  N/A"
        print(
            f"{e['prompt_id']:>2} {e['prompt_name'][:26]:<26} {e['temperature']:>5.1f} "
            f"{m['format_conformance']:>7.2f} {det:>7} {judge:>6} "
            f"{m['info_density']:>7.2f} {m['overall_score']:>7.1f}/10"
        )
    print(f"{'=' * 90}")


def main():
    parser = argparse.ArgumentParser(
        description="Оценка качества промптов по результатам тестов"
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Пропустить LLM-as-a-judge (только локальные метрики)",
    )
    parser.add_argument(
        "--prompt-ids",
        type=int,
        nargs="+",
        default=None,
        help="ID промптов для оценки (по умолчанию все)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("📊 Оценка качества промптов")
    print(f"   Модель: {MODEL}")
    print(f"   LLM-судья: {'выключен' if args.no_judge else 'включён'}")
    print("=" * 60)

    if not args.no_judge and not PROXY_API_KEY:
        print("⚠️  PROXY_API_KEY не найден — LLM-судья будет пропущен.")

    # Загружаем данные
    prompts_map = load_prompts_map(PROMPTS_JSON)
    results = load_test_results(TESTS_DIR)
    groups = group_results(results)

    # Фильтруем по ID, если указано
    if args.prompt_ids:
        groups = {k: v for k, v in groups.items() if k[0] in args.prompt_ids}
        print(f"📌 Отфильтровано по ID {args.prompt_ids}: {len(groups)} групп")

    if not groups:
        print("Нет результатов для оценки. Завершение.")
        sys.exit(1)

    print(f"\nГрупп к оценке: {len(groups)}")

    # Оценка
    evaluations = evaluate(prompts_map, groups, use_judge=not args.no_judge)

    # Вывод и сохранение
    print_eval_table(evaluations)

    json_path = TESTS_DIR / "evaluation.json"
    md_path = TESTS_DIR / "evaluation.md"
    save_evaluation_json(evaluations, json_path)
    save_evaluation_md(evaluations, md_path)

    print(f"\n📁 JSON: {json_path.relative_to(BASE_DIR)}")
    print(f"📁 Markdown: {md_path.relative_to(BASE_DIR)}")
    print(f"\n{'=' * 60}")
    print("✅ Оценка завершена!")
    print("=" * 60)


if __name__ == "__main__":
    main()
