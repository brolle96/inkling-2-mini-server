"""A tiny inventory module used by the shop service."""
from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    price: float
    quantity: int = 0
    tags: list = field(default_factory=list)


class Inventory:
    def __init__(self):
        self._items = {}

    def add(self, item: Item) -> None:
        if item.name in self._items:
            self._items[item.name].quantity += item.quantity
        else:
            self._items[item.name] = item

    def remove(self, name: str, quantity: int = 1) -> None:
        item = self._items[name]
        if quantity > item.quantity:
            raise ValueError("not enough stock")
        item.quantity -= quantity
        if item.quantity == 0:
            del self._items[name]

    def get(self, name: str) -> Item:
        return self._items[name]

    def names(self):
        return sorted(self._items)
