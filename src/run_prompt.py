"""
Скрипт для запуска промптов через ProxyAPI.

Запускает два промпта (до и после улучшения), сохраняет результаты
в файлы results/result_before.json и results/result_after.json.
Поддерживает mock-режим при отсутствии API-ключа.
"""

import json
import os
import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

# ─── Конфигурация ────────────────────────────────────────────────
PROMPT_BEFORE = "prompts/prompt_before.txt"
PROMPT_AFTER = "prompts/prompt_after.txt"
RESULT_BEFORE = "results/result_before.json"
RESULT_AFTER = "results/result_after.json"

load_dotenv()

PROXY_API_KEY = os.getenv("PROXY_API_KEY")
PROXY_API_URL = os.getenv("PROXY_API_URL", "https://api.proxyapi.ru/openai/v1/chat/completions")
MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))


# ─── Утилиты ─────────────────────────────────────────────────────

def extract_json_from_markdown(text: str) -> str:
    """Извлекает JSON из Markdown-блока ```json ... ``` если он есть."""
    pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def load_prompt(path: str) -> str:
    """Загружает текст промпта из файла."""
    prompt_path = Path(path)
    if not prompt_path.exists():
        print(f"[Ошибка] Файл промпта не найден: {path}")
        sys.exit(1)
    return prompt_path.read_text(encoding="utf-8")


def run_proxyapi_prompt(prompt_text: str) -> str:
    """Выполняет запрос к ProxyAPI и возвращает ответ."""
    if not PROXY_API_KEY:
        return None

    headers = {
        "Authorization": f"Bearer {PROXY_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt_text},
        ],
        "temperature": TEMPERATURE,
    }

    response = requests.post(PROXY_API_URL, headers=headers, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]


def run_mock_prompt(prompt_text: str) -> dict:
    """
    Mock-ответ для демонстрации без API-ключа.
    Возвращает словарь с расчётами для тестовых данных.
    """
    return {
        "title": "Беспроводные наушники: скидка 15%, итого 13 583.00 ₽",
        "steps": [
            "Сумма скидки на единицу: 7990 * 15 / 100 = 1198.50 ₽",
            "Цена после скидки за единицу: 7990 - 1198.50 = 6791.50 ₽",
            "Итоговая стоимость покупки: 6791.50 * 2 = 13 583.00 ₽",
        ],
        "notes": [
            "Итоговая цена за одну единицу: 6791.50 ₽",
            "Общая сумма скидки: 2397.00 ₽",
            "Итоговая стоимость всей покупки: 13 583.00 ₽",
        ],
    }


def save_result(data: dict, path: str) -> None:
    """Сохраняет результат в JSON-файл."""
    result_path = Path(path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  → Результат сохранён: {path}")


# ─── Основная логика ────────────────────────────────────────────


def run_prompt(prompt_label: str, prompt_path: str, result_path: str) -> dict:
    """Запускает один промпт и сохраняет результат."""
    print(f"\n{'=' * 60}")
    print(f"Запуск: {prompt_label}")
    print(f"{'=' * 60}")

    prompt_text = load_prompt(prompt_path)
    print(f"Промпт загружен из: {prompt_path}")

    if not PROXY_API_KEY:
        print("⚠️  API-ключ не найден. Используется mock-режим (демонстрация).")
        raw_response = json.dumps(run_mock_prompt(prompt_text), ensure_ascii=False)
    else:
        print(f"Модель: {MODEL}, temperature: {TEMPERATURE}")
        raw_response = run_proxyapi_prompt(prompt_text)
        if raw_response is None:
            print("[Ошибка] Не получен ответ от API. Переключается на mock-режим.")
            raw_response = json.dumps(run_mock_prompt(prompt_text), ensure_ascii=False)

    # Извлекаем JSON из Markdown-обёртки
    cleaned = extract_json_from_markdown(raw_response)

    # Парсим JSON
    try:
        result = json.loads(cleaned)
        print("✓ JSON валиден")
    except json.JSONDecodeError as e:
        print(f"✗ Ошибка парсинга JSON: {e}")
        # Сохраняем как есть с пометкой
        result = {"raw_response": raw_response, "parse_error": str(e)}

    save_result(result, result_path)
    return result


def main():
    print("─" * 60)
    print("Промпт-инжиниринг: помощник для расчёта скидки")
    print("─" * 60)

    if not PROXY_API_KEY:
        print(
            "\n⚠️  PROXY_API_KEY не найден в .env.\n"
            "Создайте файл .env на основе .env.example:\n"
            "  cp .env.example .env\n"
            "Заполните PROXY_API_KEY=ваш_ключ\n"
            "Сейчас будет запущен mock-режим для демонстрации.\n"
        )

    # Запуск промпта «до»
    result_before = run_prompt("prompt_before.txt", PROMPT_BEFORE, RESULT_BEFORE)

    # Запуск промпта «после»
    result_after = run_prompt("prompt_after.txt", PROMPT_AFTER, RESULT_AFTER)

    print(f"\n{'=' * 60}")
    print("Готово!")
    print(f"  До:   {RESULT_BEFORE}")
    print(f"  После: {RESULT_AFTER}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
