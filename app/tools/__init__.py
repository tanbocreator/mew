"""工具注册表（spec §6.1）。

路由绑定模型、编排执行、测试断言工具清单，全从这一处拿。散在各处的结果是
"新加了一个工具但忘了绑"——症状是模型偶尔不调某个工具，看起来像运气问题。

**工具清单本身就是 Prompt 的一部分**：加一个工具等于给模型多一个选择，
所以加工具要连同评估集一起改，不能只改代码。
"""

from langchain_core.tools import BaseTool

from app.tools.faq import query_faq
from app.tools.logistics import query_logistics
from app.tools.order import query_order
from app.tools.product import query_product
from app.tools.ticket import create_ticket

# 顺序即模型看到的顺序。前两个是演示里最常走的路径，`create_ticket`
# 放最后收尾——它是个有副作用的工具，排前面会让模型更容易顺手建单。
ALL_TOOLS: list[BaseTool] = [
    query_order,
    query_logistics,
    query_faq,
    query_product,
    create_ticket,
]

TOOLS_BY_NAME: dict[str, BaseTool] = {tool.name: tool for tool in ALL_TOOLS}
