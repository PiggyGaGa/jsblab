"""Script to list jsblab environments."""

import jsblab
import jsblab.tasks
import tyro
from jsblab.tasks.registry import list_tasks
from prettytable import PrettyTable


def list_environments(keyword: str | None = None):
    """List all registered environments.

    Args:
      keyword: Optional filter to only show environments containing this keyword.
    """
    table = PrettyTable(["#", "Task ID"])
    table.title = "Available Environments in jsblab"
    table.align["Task ID"] = "l"

    all_tasks = list_tasks()
    idx = 0
    for task_id in all_tasks:
        try:
            # Optionally filter by keyword.
            if keyword and keyword.lower() not in task_id.lower():
                continue

            table.add_row([idx + 1, task_id])
            idx += 1
        except Exception:
            continue

    print(table)
    if idx == 0:
        msg = "[INFO] No tasks matched"
        if keyword:
            msg += f" keyword '{keyword}'"
        print(msg)
    return idx


def main():
    return tyro.cli(list_environments, config=jsblab.TYRO_FLAGS)


if __name__ == "__main__":
    main()
