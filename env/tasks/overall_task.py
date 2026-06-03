# 本文件用于定义 overall 阶段的任务拼接逻辑。

"""Overall task composition helper."""

from env.tasks import make_horizontal_task, make_vertical_task


class OverallTask:
    """Container for two-stage task."""

    def __init__(self) -> None:
        self.horizontal = make_horizontal_task()
        self.vertical = make_vertical_task()
