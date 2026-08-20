"""
Скрипт для тестирования промптов из prompts.json при различных температурах.

Загружает набор промптов, для каждого собирает полный промпт
(role → context → question → format → test_input) и отправляет
в ProxyAPI при заданных значениях temperature.

Результаты сохраняются в results/tests/ — по одному файлу на каждый
промпт × температура, плюс сводный отчёт summary.json.

Использование:
  python src/run_prompts_test.py                          # дефолтные температуры
  python src/run_prompts_test.py --temps 0.0 0.5 1.0      # свои температуры
  python src/run_prompts_test.py --prompt-ids 1 3 5       # только выбранные промпты
  python src/run_prompts_test.py --repeats 3              # повторов каждого запроса
"""

import argparse
import json
import os
import sys
import time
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
RESULTS_DIR = BASE_DIR / "results" / "tests"

DEFAULT_TEMPS = [0.0, 0.3, 0.7, 1.0]


# ─── Загрузка промптов ──────────────────────────────────────────

def load_prompts(path: Path) -> list:
    """Загружает список промптов из JSON-файла."""
    if not path.exists():
        print(f"[Ошибка] Файл промптов не найден: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts = data.get("prompts", [])
    print(f"📝 Загружено промптов: {len(prompts)} из {path.name}")
    return prompts


def build_messages(prompt: dict) -> list:
    """
    Собирает messages для API из полей промпта.

    role → system-сообщение
    context + question + format + test_input → user-сообщение
    """
    system_content = prompt["role"]
    user_content = (
        f"Контекст:\n{prompt['context']}\n\n"
        f"Задача:\n{prompt['question']}\n\n"
        f"Формат ответа:\n{prompt['format']}\n\n"
        f"Входные данные:\n{prompt['test_input']}"
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


# ─── Запрос к ProxyAPI ──────────────────────────────────────────

def call_proxyapi(messages: list, temperature: float) -> dict:
    """
    Отправляет запрос к ProxyAPI и возвращает распарсенный ответ.

    Возвращает словарь:
      {
        "content": str,      # текст ответа модели
        "elapsed": float,    # время запроса в секундах
        "error": str | None  # сообщение об ошибке, если есть
      }
    """
    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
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


# ─── Сохранение результатов ─────────────────────────────────────

def save_result(prompt: dict, temperature: float, result: dict, repeat: int) -> Path:
    """Сохраняет результат одного запроса в JSON-файл."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = prompt["name"].replace(" ", "_").lower()
    filename = f"p{prompt['id']}_{safe_name}_t{temperature}_r{repeat}.json"
    filepath = RESULTS_DIR / filename

    output = {
        "prompt_id": prompt["id"],
        "prompt_name": prompt["name"],
        "model": MODEL,
        "temperature": temperature,
        "repeat": repeat,
        "elapsed_sec": result["elapsed"],
        "error": result["error"],
        "response": result["content"],
    }
    filepath.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return filepath


def save_summary(summary: list) -> Path:
    """Сохраняет сводный отчёт по всем запускам."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = RESULTS_DIR / "summary.json"
    filepath.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return filepath


# ─── Основная логика ────────────────────────────────────────────

def run_tests(prompts: list, temps: list, repeats: int) -> list:
    """Прогоняет все промпты × температуры × повторения."""
    summary = []

    total = len(prompts) * len(temps) * repeats
    done = 0

    for prompt in prompts:
        messages = build_messages(prompt)
        print(f"\n{'─' * 60}")
        print(f"Промпт #{prompt['id']}: {prompt['name']}")
        print(f"{'─' * 60}")

        for temp in temps:
            for rep in range(1, repeats + 1):
                done += 1
                label = f"t={temp} r={rep}"
                print(f"  [{done}/{total}] {label} ...", end=" ", flush=True)

                if not PROXY_API_KEY:
                    # Mock-режим
                    result = {
                        "content": "[mock] Нет PROXY_API_KEY — ответ не сгенерирован.",
                        "elapsed": 0.0,
                        "error": "NO_API_KEY",
                    }
                else:
                    result = call_proxyapi(messages, temp)

                if result["error"]:
                    print(f"❌ {result['error']} ({result['elapsed']}с)")
                else:
                    print(f"✅ ({result['elapsed']}с, {len(result['content'])} симв.)")

                filepath = save_result(prompt, temp, result, rep)

                summary.append({
                    "prompt_id": prompt["id"],
                    "prompt_name": prompt["name"],
                    "temperature": temp,
                    "repeat": rep,
                    "elapsed_sec": result["elapsed"],
                    "error": result["error"],
                    "response_len": len(result["content"]) if result["content"] else 0,
                    "result_file": str(filepath.relative_to(BASE_DIR)),
                })

    return summary


def print_summary_table(summary: list) -> None:
    """Выводит сводную таблицу результатов в консоль."""
    print(f"\n{'=' * 70}")
    print("Сводная таблица результатов")
    print(f"{'=' * 70}")
    header = f"{'Промпт':<30} {'Temp':>5} {'Повт':>4} {'Время':>7} {'Длина':>7} {'Статус':>8}"
    print(header)
    print("-" * 70)
    for row in summary:
        status = "❌" if row["error"] else "✅"
        name = row["prompt_name"][:28]
        print(
            f"{name:<30} {row['temperature']:>5.1f} {row['repeat']:>4} "
            f"{row['elapsed_sec']:>6.1f}с {row['response_len']:>7} {status:>8}"
        )
    print(f"{'=' * 70}")


def main():
    parser = argparse.ArgumentParser(
        description="Тестирование промптов из prompts.json при разных температурах"
    )
    parser.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=DEFAULT_TEMPS,
        help=f"Значения температуры (по умолчанию: {DEFAULT_TEMPS})",
    )
    parser.add_argument(
        "--prompt-ids",
        type=int,
        nargs="+",
        default=None,
        help="ID промптов для запуска (по умолчанию все)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Количество повторов каждого запроса (по умолчанию: 1)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("🧪 Тестирование промптов через ProxyAPI")
    print(f"   Модель: {MODEL}")
    print(f"   Температуры: {args.temps}")
    print(f"   Повторов: {args.repeats}")
    print("=" * 60)

    if not PROXY_API_KEY:
        print(
            "\n⚠️  PROXY_API_KEY не найден в .env — будет запущен mock-режим.\n"
            "   Результаты будут содержать заглушку вместо реального ответа LLM.\n"
        )

    # Загружаем промпты
    prompts = load_prompts(PROMPTS_JSON)

    # Фильтруем по ID, если указано
    if args.prompt_ids:
        prompts = [p for p in prompts if p["id"] in args.prompt_ids]
        print(f"📌 Отфильтровано промптов по ID {args.prompt_ids}: {len(prompts)}")

    if not prompts:
        print("Нет промптов для запуска. Завершение.")
        sys.exit(1)

    # Прогон
    summary = run_tests(prompts, args.temps, args.repeats)

    # Сводный отчёт
    print_summary_table(summary)
    summary_path = save_summary(summary)
    print(f"\n📊 Сводный отчёт сохранён: {summary_path.relative_to(BASE_DIR)}")
    print(f"📁 Отдельные результаты: {RESULTS_DIR.relative_to(BASE_DIR)}/")
    print(f"\n{'=' * 60}")
    print("✅ Тестирование завершено!")
    print("=" * 60)


if __name__ == "__main__":
    main()
