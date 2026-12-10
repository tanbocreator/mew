import json
import pytest
from langchain_core.tools import tool

from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.registry import (
    ToolRegistryError,
    load_plugins,
    register_tool,
    registry_specs,
    reset_registry_for_tests,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()
    yield
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()


def test_builtins_have_name_description_and_schema():
    specs = registry_specs()
    assert [s.name for s in specs] == [
        "query_order", "query_logistics", "query_faq",
        "query_product", "create_ticket",
    ]
    for spec in specs:
        assert spec.name and spec.description
        assert spec.parameters["type"] == "object"
    by_name = {s.name: s for s in specs}
    assert by_name["create_ticket"].permission == "write"
    assert by_name["query_faq"].max_retries == 0


def test_duplicate_registration_raises():
    @tool
    def query_order(order_id: str) -> str:
        """重复。"""
        return order_id

    with pytest.raises(ToolRegistryError):
        register_tool(query_order)


def test_plugin_directory_auto_discovery(tmp_path):
    plugin = tmp_path / "extra_tool.py"
    plugin.write_text(
        "from langchain_core.tools import tool\n"
        "from app.tools.registry import register_tool\n"
        "@tool\n"
        "def plugin_echo(text: str) -> str:\n"
        "    \"\"\"回显文本。\"\"\"\n"
        "    return text\n"
        "register_tool(plugin_echo)\n",
        encoding="utf-8",
    )
    assert load_plugins(tmp_path) == 1
    catalog.reset_for_tests()          # catalog 是快照；注册后要重建
    assert catalog.get("plugin_echo") is not None


def test_snapshot_is_plain_json():
    json.dumps(catalog.snapshot(), ensure_ascii=False)


def test_compat_exports_match_catalog():
    assert [t.name for t in ALL_TOOLS] == [s.name for s in catalog.specs()]
    assert set(TOOLS_BY_NAME) == {s.name for s in catalog.specs()}
