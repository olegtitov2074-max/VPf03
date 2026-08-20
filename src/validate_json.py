"""
Скрипт валидации JSON-результатов промптов.

Проверяет:
- валидность JSON;
- наличие обязательных ключей: title, steps, notes;
- что steps и notes — массивы;
- что notes содержит не более трёх элементов.

Использование:
  python src/validate_json.py results/result_after.json

Возвращает код 0 при успешной проверке, ненулевой — при ошибке.
"""

import json
import sys
from pathlib import Path


def validate_json(file_path: str) -> bool:
    """
    Валидирует JSON-файл по схеме промпта.
    Возвращает True при успехе, False при ошибке.
    """
    path = Path(file_path)

    # 1. Проверка существования файла
    if not path.exists():
        print(f"[Ошибка] Файл не найден: {file_path}")
        return False

    # 2. Парсинг JSON
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"✓ JSON валиден: {file_path}")
    except json.JSONDecodeError as e:
        print(f"✗ Неверный формат JSON: {e}")
        return False

    # 3. Проверка наличия ключей
    required_keys = ["title", "steps", "notes"]
    for key in required_keys:
        if key not in data:
            print(f"✗ Отсутствует обязательный ключ: «{key}»")
            return False
        print(f"✓ Ключ «{key}» присутствует")

    # 4. Проверка типов steps и notes
    if not isinstance(data["steps"], list):
        print(f"✗ Ключ «steps» должен быть массивом, получен: {type(data['steps']).__name__}")
        return False
    print(f"✓ steps — массив ({len(data['steps'])} элементов)")

    if not isinstance(data["notes"], list):
        print(f"✗ Ключ «notes» должен быть массивом, получен: {type(data['notes']).__name__}")
        return False
    print(f"✓ notes — массив ({len(data['notes'])} элементов)")

    # 5. Проверка ограничения на notes
    if len(data["notes"]) > 3:
        print(f"✗ notes содержит {len(data['notes'])} элементов (максимум 3)")
        return False
    print(f"✓ notes не превышает 3 элемента")

    print(f"\n✓ Все проверки пройдены для: {file_path}")
    return True


def main():
    if len(sys.argv) < 2:
        print("Использование: python src/validate_json.py <путь_к_файлу.json>")
        print("\nПримеры:")
        print("  python src/validate_json.py results/result_after.json")
        print("  python src/validate_json.py results/result_before.json")
        sys.exit(1)

    file_path = sys.argv[1]
    success = validate_json(file_path)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
