"""Java support: the parser, the linker rules Java needs, blast radius over a
Maven layout, test-runner detection and the reviewer canary.

The fixture is a small Maven project whose right answers are knowable by
hand. `OrderService` reaches its gateway only through an injected field
(`gateway.charge(...)`), the unit test refers to its subject with no import
(same package), and a second `Order` class in another package is the trap
that plain name matching falls into.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codeforge.agents.test_agent import TestAgent
from codeforge.graph.repomap import _is_test, _package
from codeforge.graph.schema import EdgeKind, NodeKind
from codeforge.parsing.base import get_parser_for, supported_extensions
from codeforge.trust.canary import plan_trials
from codeforge.trust.diffs import parse_diff
from codeforge.trust.impact import ImpactAnalyzer
from trust_helpers import index_repo, write_repo

MAIN = "src/main/java/com/acme/shop"
TEST = "src/test/java/com/acme/shop"

FILES = {
    "pom.xml": "<project><modelVersion>4.0.0</modelVersion></project>\n",
    f"{MAIN}/payment/PaymentGateway.java": (
        "package com.acme.shop.payment;\n\n"
        "/** Charges a customer. */\n"
        "public interface PaymentGateway {\n"
        "    Receipt charge(String customer, long cents);\n"
        "}\n"),
    f"{MAIN}/payment/Receipt.java": (
        "package com.acme.shop.payment;\n\n"
        "public record Receipt(String id, long cents) {\n"
        "    public boolean isFree() {\n"
        "        return cents == 0;\n"
        "    }\n"
        "}\n"),
    f"{MAIN}/payment/StripeGateway.java": (
        "package com.acme.shop.payment;\n\n"
        "public class StripeGateway implements PaymentGateway {\n"
        "    private int calls = 0;\n\n"
        "    @Override\n"
        "    public Receipt charge(String customer, long cents) {\n"
        "        if (cents <= 0) throw new IllegalArgumentException(\"cents\");\n"
        "        calls = calls + 1;\n"
        "        String id = customer + \"-\" + calls;\n"
        "        return new Receipt(id, cents);\n"
        "    }\n"
        "}\n"),
    f"{MAIN}/order/Order.java": (
        "package com.acme.shop.order;\n\n"
        "import java.util.ArrayList;\n"
        "import java.util.List;\n\n"
        "/** A customer's order. */\n"
        "public class Order {\n"
        "    private final List<Long> items = new ArrayList<>();\n"
        "    private final String customer;\n\n"
        "    public Order(String customer) {\n"
        "        this.customer = customer;\n"
        "    }\n\n"
        "    public void add(long cents, int quantity) {\n"
        "        if (quantity < 1) throw new IllegalArgumentException(\"quantity\");\n"
        "        for (int i = 0; i < quantity; i++) {\n"
        "            items.add(cents);\n"
        "        }\n"
        "    }\n\n"
        "    public long total() {\n"
        "        long sum = 0;\n"
        "        for (long c : items) {\n"
        "            sum = sum + c;\n"
        "        }\n"
        "        return sum;\n"
        "    }\n\n"
        "    public boolean isEmpty() {\n"
        "        return items.size() == 0;\n"
        "    }\n\n"
        "    public boolean isLarge(long limit) {\n"
        "        boolean big = total() > limit;\n"
        "        return big && !isEmpty();\n"
        "    }\n\n"
        "    public String customer() {\n"
        "        return customer;\n"
        "    }\n"
        "}\n"),
    f"{MAIN}/order/BaseService.java": (
        "package com.acme.shop.order;\n\n"
        "public abstract class BaseService {\n"
        "    protected void audit(String event, Order order) {\n"
        "        if (order == null) return;\n"
        "        System.out.println(event);\n"
        "    }\n"
        "}\n"),
    f"{MAIN}/order/OrderService.java": (
        "package com.acme.shop.order;\n\n"
        "import com.acme.shop.payment.PaymentGateway;\n"
        "import com.acme.shop.payment.Receipt;\n\n"
        "/** Checks out orders through a payment gateway. */\n"
        "public class OrderService extends BaseService {\n"
        "    private final PaymentGateway gateway;\n\n"
        "    public OrderService(PaymentGateway gateway) {\n"
        "        this.gateway = gateway;\n"
        "    }\n\n"
        "    public Receipt checkout(Order order) {\n"
        "        if (order.isEmpty()) throw new IllegalStateException(\"empty order\");\n"
        "        Receipt receipt = gateway.charge(order.customer(), order.total());\n"
        "        audit(\"checkout\", order);\n"
        "        return receipt;\n"
        "    }\n"
        "}\n"),
    # same simple name, different package: must never catch order/ references
    f"{MAIN}/legacy/Order.java": (
        "package com.acme.shop.legacy;\n\n"
        "public class Order {\n"
        "    public long total() { return 0; }\n"
        "}\n"),
    f"{TEST}/order/OrderServiceTest.java": (
        "package com.acme.shop.order;\n\n"
        "import com.acme.shop.payment.Receipt;\n"
        "import com.acme.shop.payment.StripeGateway;\n"
        "import org.junit.jupiter.api.Test;\n"
        "import static org.junit.jupiter.api.Assertions.assertEquals;\n\n"
        "class OrderServiceTest {\n"
        "    @Test\n"
        "    void checkoutChargesTheTotal() {\n"
        "        Order order = new Order(\"ann\");\n"
        "        order.add(150, 2);\n"
        "        Receipt r = new OrderService(new StripeGateway()).checkout(order);\n"
        "        assertEquals(300, r.cents());\n"
        "    }\n"
        "}\n"),
    # a TypeScript caller of a same-named function: resolution stays in-family
    "web/app.ts": (
        "export function pay(x: number) {\n"
        "  return charge('ann', x);\n"
        "}\n"),
}


def _parse(path: str, src: str):
    return get_parser_for(path).parse(path, src)


def _sym(parsed, qname):
    return next(s for s in parsed.symbols if s.qualified_name == qname)


def _targets(parsed, src_suffix: str, kind: str) -> set[str]:
    return {r.target for r in parsed.refs if r.kind == kind and r.src_qualified.endswith(src_suffix)}


# ---------------- parser ------------------------------------------------------

def test_java_is_a_supported_extension():
    assert ".java" in supported_extensions()


def test_module_is_the_primary_types_fully_qualified_name():
    p = _parse(f"{MAIN}/order/OrderService.java", FILES[f"{MAIN}/order/OrderService.java"])
    assert p.language == "java" and p.module_name == "com.acme.shop.order.OrderService"
    cls = _sym(p, "com.acme.shop.order.OrderService")
    assert cls.kind == NodeKind.CLASS and cls.parent == ""
    assert cls.docstring == "Checks out orders through a payment gateway."
    assert p.docstring == cls.docstring


def test_methods_constructors_and_fields_have_real_spans():
    p = _parse(f"{MAIN}/order/Order.java", FILES[f"{MAIN}/order/Order.java"])
    total = _sym(p, "com.acme.shop.order.Order.total")
    assert (total.kind, total.start_line, total.end_line) == (NodeKind.METHOD, 22, 28)
    assert total.signature == "public long total()"
    ctor = _sym(p, "com.acme.shop.order.Order.Order")
    assert ctor.metadata["constructor"] is True and ctor.parent == "com.acme.shop.order.Order"
    items = _sym(p, "com.acme.shop.order.Order.items")
    assert items.kind == NodeKind.VARIABLE and items.metadata["type"] == "List<Long>"


def test_braces_and_keywords_inside_comments_strings_and_text_blocks_are_inert():
    src = (
        "package a;\n"
        "public class Tricky {\n"
        "    // class Fake { void nope() {} }\n"
        "    private String s = \"{ class Nope {\";\n"
        "    private char c = '{';\n"
        "    /* } } } */\n"
        "    private String block = \"\"\"\n"
        "        interface Ghost { void boo(); }\n"
        "        \"\"\";\n"
        "    public int real() {\n"
        "        return 1;\n"
        "    }\n"
        "}\n")
    p = _parse("a/Tricky.java", src)
    names = {s.qualified_name for s in p.symbols if s.kind != NodeKind.VARIABLE}
    assert names == {"a.Tricky", "a.Tricky.real"}
    assert _sym(p, "a.Tricky.real").end_line == 12
    assert _sym(p, "a.Tricky").end_line == 13


def test_nested_types_records_enums_and_interfaces():
    src = (
        "package a;\n"
        "public class Outer {\n"
        "    public interface Listener extends java.util.EventListener, Hook {\n"
        "        void fired();\n"
        "        default boolean enabled() { return true; }\n"
        "    }\n"
        "    record Point(int x, int y) implements Shape {\n"
        "        int sum() { return x + y; }\n"
        "    }\n"
        "    enum Color { RED(\"r\"), BLUE(\"b\"); Color(String code) {} }\n"
        "    @interface Marker { String value() default \"\"; }\n"
        "    void run() {\n"
        "        class Local { void hidden() {} }\n"
        "        Runnable r = new Runnable() { public void run() { tick(); } };\n"
        "    }\n"
        "    void tick() {}\n"
        "}\n")
    p = _parse("a/Outer.java", src)
    kinds = {s.qualified_name: s.kind for s in p.symbols}
    assert kinds["a.Outer.Listener"] == NodeKind.INTERFACE
    assert kinds["a.Outer.Listener.fired"] == NodeKind.METHOD
    assert kinds["a.Outer.Point"] == NodeKind.CLASS
    assert _sym(p, "a.Outer.Point").metadata["java_kind"] == "record"
    assert kinds["a.Outer.Color"] == NodeKind.CLASS
    assert kinds["a.Outer.Marker"] == NodeKind.INTERFACE
    assert _sym(p, "a.Outer.Listener.fired").metadata["abstract"] is True
    assert _sym(p, "a.Outer.Listener.enabled").metadata["abstract"] is False
    # local and anonymous classes belong to their method, not to the type's API
    assert not any("Local" in q or q.endswith(".hidden") for q in kinds)
    assert not any(q == "a.Outer.RED" or q.endswith(".RED") for q in kinds)
    assert _targets(p, "Outer.Listener", EdgeKind.EXTENDS) == {"Hook"}   # JDK type dropped
    assert _targets(p, "Outer.Point", EdgeKind.IMPLEMENTS) == {"Shape"}
    # the anonymous class's own `run()` header is not a call; its body's call is
    assert _targets(p, "Outer.run", EdgeKind.CALLS) == {"a.Outer.tick"}


def test_references_are_qualified_by_imports_fields_and_inheritance():
    p = _parse(f"{MAIN}/order/OrderService.java", FILES[f"{MAIN}/order/OrderService.java"])
    calls = _targets(p, "OrderService.checkout", EdgeKind.CALLS)
    # through the injected field's declared type, then the import
    assert "com.acme.shop.payment.PaymentGateway.charge" in calls
    assert {"Order.isEmpty", "Order.customer", "Order.total"} <= calls   # parameter type
    assert "BaseService.audit" in calls                                  # inherited
    assert not any(c.startswith("java.") or "IllegalStateException" in c for c in calls)
    imports = {r.target for r in p.refs if r.kind == EdgeKind.IMPORTS}
    assert imports == {"com.acme.shop.payment.PaymentGateway", "com.acme.shop.payment.Receipt"}
    assert all(r.src_qualified == p.module_name for r in p.refs if r.kind == EdgeKind.IMPORTS)
    assert _targets(p, "OrderService", EdgeKind.EXTENDS) == {"BaseService"}
    assert _targets(p, "OrderService.checkout", EdgeKind.RETURNS) == {
        "com.acme.shop.payment.Receipt"}


def test_static_imports_resolve_bare_calls():
    p = _parse(f"{TEST}/order/OrderServiceTest.java", FILES[f"{TEST}/order/OrderServiceTest.java"])
    calls = _targets(p, "checkoutChargesTheTotal", EdgeKind.CALLS)
    assert "org.junit.jupiter.api.Assertions.assertEquals" in calls
    assert {"Order", "OrderService", "com.acme.shop.payment.StripeGateway", "Order.add"} <= calls
    assert _sym(p, "com.acme.shop.order.OrderServiceTest.checkoutChargesTheTotal") \
        .metadata["annotations"] == ["Test"]


# ---------------- layout helpers ---------------------------------------------

def test_maven_source_roots_group_by_java_package():
    assert _package(f"{MAIN}/order/OrderService.java", 2) == "com.acme.shop.order"
    assert _package(f"{TEST}/order/OrderServiceTest.java", 2) == "com.acme.shop.order"
    assert _package("core/src/main/java/Main.java", 2) == "(default package)"
    assert _package("shop/cart.py", 2) == "shop"                     # unchanged for Python


@pytest.mark.parametrize("path,expected", [
    (f"{TEST}/order/OrderServiceTest.java", True), ("lib/OrderServiceTests.java", True),
    ("it/CheckoutIT.java", True), ("x/TestOrders.java", True), ("x/OrderTestCase.java", True),
    ("x/Testimonial.java", False), ("x/Contest.java", False), ("x/SPLIT.java", False),
    (f"{MAIN}/order/Order.java", False),
])
def test_java_test_file_conventions(path, expected):
    assert _is_test(path) is expected


@pytest.mark.parametrize("files,command", [
    ({"pom.xml": ""}, "mvn -B -q test"),
    ({"pom.xml": "", "mvnw": ""}, "./mvnw -B -q test"),
    ({"build.gradle.kts": ""}, "gradle test --console=plain -q"),
    ({"build.gradle": "", "gradlew": ""}, "./gradlew test --console=plain -q"),
])
def test_maven_and_gradle_are_detected(tmp_path: Path, files, command):
    write_repo(tmp_path, files)
    assert TestAgent.detect(tmp_path)["command"] == command


# ---------------- end to end: index, link, impact, canary ----------------------

@pytest.fixture
def java_repo(tmp_path: Path) -> Path:
    return write_repo(tmp_path / "java-shop", FILES)


@pytest.fixture
def java_shop(client, java_repo, wait_until) -> str:
    return index_repo(client, java_repo, wait_until, name="java-shop")


def _file_edges(container, repo_id) -> set[tuple[str, str]]:
    fg = ImpactAnalyzer(container.graph, container.pipeline.get_repo).file_graph(repo_id)
    return {(s, d) for s, ds in fg.deps.items() for d in ds}


def test_cross_package_dependencies_follow_imports_and_injected_fields(container, java_shop):
    edges = _file_edges(container, java_shop)
    assert (f"{MAIN}/order/OrderService.java", f"{MAIN}/payment/PaymentGateway.java") in edges
    assert (f"{MAIN}/payment/StripeGateway.java", f"{MAIN}/payment/PaymentGateway.java") in edges
    assert (f"{MAIN}/payment/StripeGateway.java", f"{MAIN}/payment/Receipt.java") in edges


def test_same_package_names_resolve_without_imports_and_never_to_the_namesake(
        container, java_shop):
    edges = _file_edges(container, java_shop)
    assert (f"{MAIN}/order/OrderService.java", f"{MAIN}/order/Order.java") in edges
    assert (f"{MAIN}/order/OrderService.java", f"{MAIN}/order/BaseService.java") in edges
    assert (f"{MAIN}/payment/PaymentGateway.java", f"{MAIN}/payment/Receipt.java") in edges
    assert (f"{TEST}/order/OrderServiceTest.java", f"{MAIN}/order/OrderService.java") in edges
    assert not any(d == f"{MAIN}/legacy/Order.java" for _, d in edges)
    assert not any(s == "web/app.ts" for s, _ in edges)            # never across families


def test_overrides_are_linked_across_an_interface(container, java_shop):
    impl = container.graph.resolve_qualified(
        java_shop, "com.acme.shop.payment.StripeGateway.charge", kinds=[NodeKind.METHOD])[0]
    over = [a["node"].qualified_name for a in
            container.graph.neighbors(impl.id, "out", [EdgeKind.OVERRIDES], limit=10)]
    assert over == ["com.acme.shop.payment.PaymentGateway.charge"]


def test_impact_of_the_gateway_interface_reaches_callers_and_their_test(container, java_shop):
    result = container.impact.for_paths(java_shop, [f"{MAIN}/payment/PaymentGateway.java"])
    rings = {d["path"]: d["depth"] for d in result["dependents"]}
    assert rings[f"{MAIN}/order/OrderService.java"] == 1
    assert rings[f"{MAIN}/payment/StripeGateway.java"] == 1
    gateway = result["changed"][0]
    assert f"{TEST}/order/OrderServiceTest.java" in gateway["tests"]
    assert f"{MAIN}/legacy/Order.java" not in rings


def test_canary_plants_bugs_in_java_methods(container, java_shop, java_repo):
    trials = plan_trials(container.graph, java_shop, java_repo, canaries=6, controls=2, seed=11)
    java = [t for t in trials if t["language"] == "java"]
    assert len([t for t in java if t["kind"] == "canary"]) >= 4
    assert len({t["operator"] for t in java if t["kind"] == "canary"}) >= 3
    for t in java:
        assert t["path"].startswith(MAIN)                  # never in tests
        change = parse_diff(t["diff"])[0]
        assert change.path == t["path"] and change.new_lines
        if t["kind"] == "canary" and t["operator"] != "drop-guard":
            assert set(t["lines"]) <= change.new_lines, t


def test_java_doc_comment_cover_goes_above_annotations(java_repo):
    from codeforge.trust import mutations as M
    src = (java_repo / f"{MAIN}/payment/StripeGateway.java").read_text()
    (cover,) = M.js_covers(src, 7, "charge", above_annotations=True)
    lines = cover.new_source.splitlines()
    assert lines[5].strip() == "/** Charge. */" and lines[6].strip() == "@Override"
