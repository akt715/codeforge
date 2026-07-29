"""HTML → text: link targets kept, page furniture dropped.

Both behaviours exist for retrieval quality rather than tidiness, so the
assertions are written in those terms: an address the assistant could answer
with must survive into the text, and boilerplate that repeats on every page of
a site must not.
"""

from __future__ import annotations

from codeforge.integrations.doc_connectors import html_to_text
from codeforge.knowledge import html_to_markdown_text

PAGE = """
<html><head><title>Leave</title><style>b{}</style></head><body>
  <nav><a href="/">Home</a> <a href="/docs">Docs</a> <a href="/pricing">Pricing</a></nav>
  <header><a href="/login">Log in</a></header>
  <main>
    <h1>Leave policy</h1>
    <p>Staff get 25 days. Full details in the
       <a href="/policies/leave">leave policy</a>.</p>
    <p>Ask <a href="mailto:hr@acme.com">HR</a> or see
       <a href="#faq">the FAQ</a>.</p>
  </main>
  <aside><a href="/promo">Try Acme Pro</a></aside>
  <footer><a href="/privacy">Privacy</a> &copy; 2026 Acme</footer>
</body></html>
"""


def test_link_target_is_preserved_as_markdown_and_made_absolute():
    text = html_to_markdown_text(PAGE, base_url="https://intranet.acme.com/hr/leave")

    assert "[leave policy](https://intranet.acme.com/policies/leave)" in text
    # The words still read as prose — the address is added, not substituted.
    assert "Full details in the [leave policy]" in text


def test_page_furniture_is_dropped():
    text = html_to_markdown_text(PAGE, base_url="https://intranet.acme.com/")

    assert "Leave policy" in text and "25 days" in text
    for boilerplate in ("Pricing", "Log in", "Try Acme Pro", "Privacy"):
        assert boilerplate not in text, f"{boilerplate!r} is furniture, not content"


def test_links_that_add_nothing_are_flattened():
    text = html_to_markdown_text(PAGE, base_url="https://intranet.acme.com/")

    assert "the FAQ" in text and "](#faq)" not in text          # in-page jump
    assert "[HR](mailto:hr@acme.com)" in text                    # who to ask: worth keeping

    same = html_to_markdown_text('<p><a href="https://x.com/a">https://x.com/a</a></p>')
    assert same == "https://x.com/a"                            # text already is the address

    script = html_to_markdown_text('<p><a href="javascript:void(0)">Print</a></p>')
    assert script == "Print"


def test_relative_links_stay_relative_without_a_base_url():
    """An uploaded file has no source address; inventing one would be worse."""
    text = html_to_markdown_text('<p><a href="/policies/leave">leave policy</a></p>')
    assert text == "[leave policy](/policies/leave)"


def test_confluence_storage_format_still_flattens():
    """The original contract of html_to_text, which now shares one parser."""
    text = html_to_text("<h1>Title</h1><p>First &amp; second</p>"
                        "<ul><li>one</li><li>two</li></ul><script>alert(1)</script>")
    assert "First & second" in text
    assert "one" in text and "two" in text
    assert "<" not in text and "alert" not in text


def test_uploaded_html_file_keeps_link_targets(client, tmp_path):
    """End to end: the upload route stores the markdown link, so retrieval can
    return an address rather than a promise of one."""
    page = tmp_path / "handbook.html"
    page.write_text('<main><p>See the <a href="https://acme.com/leave">leave '
                    'policy</a> for details.</p></main><nav><a href="/x">Home</a></nav>')

    resp = client.post("/api/knowledge/upload", data={"scope": "personal"},
                       files=[("files", ("handbook.html", page.read_bytes(), "text/html"))])
    assert resp.json()["added"] == 1

    entry = client.get("/api/knowledge/personal").json()[0]
    assert "[leave policy](https://acme.com/leave)" in entry["content"]
    assert "Home" not in entry["content"]
