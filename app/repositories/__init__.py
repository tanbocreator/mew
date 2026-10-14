"""仓储层：全部落库操作走这里（spec §4.2）。

依赖方向 models → repositories：本目录只许 import app.models 与
sqlalchemy，不允许向上 import tools / routers 里的东西。
"""
