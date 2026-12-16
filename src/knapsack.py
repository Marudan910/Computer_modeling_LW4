"""Оптимизация комплектации аварийно-ремонтного набора (задача о рюкзаке 0/1)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable
import argparse
import csv
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Item:
    name: str
    weight: int
    value: int

ITEMS = [
    Item("Набор гаечных ключей", 4, 9),
    Item("Мультиметр", 2, 10),
    Item("Аккумуляторный шуруповёрт", 3, 8),
    Item("Комплект отвёрток", 1, 5),
    Item("Пассатижи", 1, 4),
    Item("Измерительная рулетка", 1, 3),
    Item("Набор шестигранников", 1, 4),
    Item("Переносной фонарь", 2, 7),
    Item("Запасной аккумулятор", 2, 8),
    Item("Комплект предохранителей", 1, 6),
    Item("Изолента и термоусадка", 1, 5),
    Item("Кабельные наконечники", 2, 6),
    Item("Компактный домкрат", 5, 8),
    Item("Защитные перчатки", 1, 4),
    Item("Аптечка", 2, 9),
    Item("Портативный паяльник", 2, 7),
    Item("Набор сверл", 2, 5),
    Item("Запасной ремкомплект", 3, 9),
]
CAPACITY = 18

def totals(items: list[Item], indices: Iterable[int]) -> tuple[int, int]:
    chosen = list(indices)
    return sum(items[i].weight for i in chosen), sum(items[i].value for i in chosen)

def greedy(items: list[Item], capacity: int, strategy: str) -> tuple[list[int], int, int]:
    """Жадный выбор: value, lightest, или density=value/weight."""
    if strategy == "value":
        key = lambda i: (items[i].value, -items[i].weight)
    elif strategy == "lightest":
        key = lambda i: (-items[i].weight, items[i].value)
    elif strategy == "density":
        key = lambda i: (items[i].value / items[i].weight, items[i].value)
    else:
        raise ValueError("strategy должен быть value, lightest или density")
    order = sorted(range(len(items)), key=key, reverse=True)
    selected, used = [], 0
    for i in order:
        if used + items[i].weight <= capacity:
            selected.append(i)
            used += items[i].weight
    weight, value = totals(items, selected)
    return selected, weight, value

def brute_force(items: list[Item], capacity: int) -> tuple[list[int], int, int]:
    """Точный полный перебор всех 2**n комбинаций."""
    n = len(items)
    best_mask, best_value, best_weight = 0, -1, 0
    for mask in range(1 << n):
        weight = value = 0
        for i, item in enumerate(items):
            if mask & (1 << i):
                weight += item.weight
                value += item.value
        if weight <= capacity and (value > best_value or
                                   (value == best_value and weight < best_weight)):
            best_mask, best_value, best_weight = mask, value, weight
    selected = [i for i in range(n) if best_mask & (1 << i)]
    return selected, best_weight, best_value

def dynamic_programming(items: list[Item], capacity: int) -> tuple[list[int], int, int]:
    """Точное решение 0/1-рюкзака табличным динамическим программированием."""
    n = len(items)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i, item in enumerate(items, start=1):
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if item.weight <= w:
                candidate = dp[i - 1][w - item.weight] + item.value
                if candidate > dp[i][w]:
                    dp[i][w] = candidate
    selected = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected.append(i - 1)
            w -= items[i - 1].weight
    selected.reverse()
    weight, value = totals(items, selected)
    return selected, weight, value

def solve_all(items: list[Item], capacity: int) -> dict:
    methods = {
        "Жадный: максимальная ценность": lambda: greedy(items, capacity, "value"),
        "Жадный: минимальный вес": lambda: greedy(items, capacity, "lightest"),
        "Жадный: ценность/вес": lambda: greedy(items, capacity, "density"),
        "Полный перебор": lambda: brute_force(items, capacity),
        "Динамическое программирование": lambda: dynamic_programming(items, capacity),
    }
    results = {}
    for name, fn in methods.items():
        start = time.perf_counter()
        indices, weight, value = fn()
        elapsed = time.perf_counter() - start
        results[name] = {
            "indices": indices, "items": [items[i].name for i in indices],
            "weight": weight, "value": value, "time_seconds": elapsed
        }
    return results

def save_outputs(items: list[Item], capacity: int, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = solve_all(items, capacity)
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Алгоритм", "Масса, кг", "Ценность, баллы", "Время, с", "Выбранные предметы"])
        for name, r in results.items():
            writer.writerow([name, r["weight"], r["value"], f'{r["time_seconds"]:.8f}', ", ".join(r["items"])])
    payload = {
        "capacity_kg": capacity,
        "items": [item.__dict__ for item in items],
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "indices"} for k, v in results.items()}
    }
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return results

def make_plots(items: list[Item], capacity: int, results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(results)
    values = [results[n]["value"] for n in names]
    weights = [results[n]["weight"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.bar(range(len(names)), values)
    ax.set_xticks(range(len(names)), ["Жадный по\nценности", "Жадный по\nмассе", "Жадный по\nценности/массе", "Полный\nперебор", "Динамическое\nпрограммирование"])
    ax.set_ylabel("Суммарная полезность, баллы")
    ax.set_title("Сравнение алгоритмов комплектации набора")
    ax.grid(axis="y", alpha=.25)
    for b, v in zip(bars, values):
        ax.text(b.get_x()+b.get_width()/2, v+.3, str(v), ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "algorithm_comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.bar(range(len(names)), weights)
    ax.axhline(capacity, linestyle="--", label=f"Ограничение {capacity} кг")
    ax.set_xticks(range(len(names)), ["Жадный по\nценности", "Жадный по\nмассе", "Жадный по\nценности/массе", "Полный\nперебор", "Динамическое\nпрограммирование"])
    ax.set_ylabel("Масса набора, кг")
    ax.set_title("Использование грузоподъёмности")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / "weight_comparison.png", dpi=170)
    plt.close(fig)

    chosen = results["Динамическое программирование"]["indices"]
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["tab:blue" if i in chosen else "lightgray" for i in range(len(items))]
    ax.barh([x.name for x in items], [x.value for x in items], color=colors)
    ax.set_xlabel("Полезность, баллы")
    ax.set_title("Предметы оптимального набора (синим отмечены выбранные)")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "selected_items.png", dpi=170)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="0/1-рюкзак: комплектация аварийно-ремонтного набора")
    parser.add_argument("--capacity", type=int, default=CAPACITY, help="предельная масса набора, кг")
    parser.add_argument("--output", type=Path, default=Path("results"), help="папка результатов")
    args = parser.parse_args()
    if args.capacity < 0:
        parser.error("capacity не может быть отрицательной")
    results = save_outputs(ITEMS, args.capacity, args.output)
    make_plots(ITEMS, args.capacity, results, args.output)
    print(f"Ограничение массы: {args.capacity} кг")
    for name, r in results.items():
        print(f"{name}: масса={r['weight']} кг, ценность={r['value']}, время={r['time_seconds']:.6f} с")
        print("  " + ", ".join(r["items"]))
    exact = results["Динамическое программирование"]["value"]
    print(f"\nТочное оптимальное значение: {exact} баллов")

if __name__ == "__main__":
    main()
