"""Parse the Normattiva AKN rendering. Source order is also the order of unnumbered paragraphs."""
import hashlib
import re
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path


def clean(text):
    return " ".join(text.split())


class ArticleParser(HTMLParser):
    """Capture only the historical article's blocks, excluding navigation and editorial notes."""

    def __init__(self):
        super().__init__()
        self.blocks = []
        self.stack = []
        self.fields = {}
        self.links = {}
        self.anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        cls = attrs.get("class", "")
        field = next((k for k in (cls, attrs.get("id")) if k in {
            "article-num-akn", "article-heading-akn", "artInizio", "artFine",
            "art-comma-div-akn", "art-just-text-akn"}), None)
        if tag == "a" and self.stack and "?urn:nir:" in attrs.get("href", ""):
            self.anchor = (attrs["href"].split("?", 1)[1], [])
        if tag == "br":
            if self.stack:
                self.stack[-1][1].append("\n")
            return
        if self.stack:
            buf = self.stack[-1][1]
            if tag in {"div", "p"}:
                buf.append(" ")
            if tag not in {"img", "hr", "input", "meta", "link", "wbr"}:
                self.stack.append((tag, buf, None))
        elif field:
            self.stack.append((tag, [], field))

    def handle_endtag(self, tag):
        if tag == "a" and self.anchor:
            urn, label = self.anchor
            self.links[clean("".join(label))] = urn
            self.anchor = None
        if not self.stack or self.stack[-1][0] != tag:
            return
        _, buf, field = self.stack.pop()
        if field == "art-comma-div-akn":
            text = clean("".join(buf))
            if text not in ("((", "))"):
                match = re.match(r"(?:\(\()?(\d+(?:-[a-z]+)?)\.\s*", text)
                if not match:
                    raise ValueError(f"Unrecognized comma marker: {text[:80]}")
                self.blocks.append((match[1], text))
        elif field == "art-just-text-akn":
            for line in "".join(buf).splitlines():
                if clean(line):
                    self.blocks.append((f"p{len(self.blocks) + 1}", clean(line)))
        elif field:
            self.fields[field] = clean("".join(buf))

    def handle_data(self, data):
        if self.anchor:
            self.anchor[1].append(data)
        if self.stack:
            # Source line wrapping is whitespace; only <br> separates unnumbered paragraphs.
            self.stack[-1][1].append(data.replace("\n", " "))


def parse_article(path: Path):
    doc, number = path.stem.split("_Art")
    raw = path.read_bytes()
    parser = ArticleParser()
    parser.feed(raw.decode("utf-8"))
    fields = parser.fields
    if fields.get("article-num-akn") != f"Art. {number}" or not parser.blocks:
        raise ValueError(f"No matching historical article in {path}")
    start = datetime.strptime(fields["artInizio"], "%d-%m-%Y").date()
    until = datetime.strptime(fields["artFine"], "%d-%m-%Y").date() if fields.get("artFine") else date.max
    if start > date(2007, 1, 1) or until < date(2009, 1, 1):
        raise ValueError(f"{path}: version outside observation window or historical snapshot")
    return [{"node_id": f"{doc}:Art{number}({part})", "doc_id": doc, "article_id": f"{doc}:Art{number}",
             "article_title": fields["article-heading-akn"], "paragraph": part, "language": "it",
             "text_it": text, "text": text, "source_file": path.name,
             "act_links": {label: urn for label, urn in parser.links.items() if label in text},
             "source_sha256": hashlib.sha256(raw).hexdigest(), "snapshot": "2009-01-01",
             "effective_from": fields["artInizio"], "effective_until": fields.get("artFine")}
            for part, text in parser.blocks]


NUM = r"\d+(?:-(?:bis|ter|quater|quinquies))?"
LIST = rf"{NUM}(?:\s*(?:,\s*|(?:e|ed|o)\s+){NUM})*"
ART = r"\b(?:articol[oi]|artt?\.)\s*"
COM = r"\bcomm[ai]\s+"
ITEM = rf"(?P<article>{LIST})(?:,\s*{COM}(?P<parts>{LIST}))?"
FORWARD = re.compile(ART + ITEM, re.I)
CONTINUATION = re.compile(r";\s*" + ITEM, re.I)
REVERSE = re.compile(COM + rf"(?P<parts>{LIST})\s+dell['’]\s*" + ART + rf"(?P<article>{NUM})", re.I)
LOCAL = re.compile(COM + rf"(?P<parts>{LIST})", re.I)
EXTERNAL = re.compile(r",?\s+(?:del(?:la)?\s+(?:stessa\s+)?)"
                      r"(legge|decreto-legge)\s+\d+\s+\w+\s+(\d{4}),?\s+n\.\s*(\d+)", re.I)


def references(chunk, ids, siblings):
    text = chunk["text_it"]
    doc, article = chunk["doc_id"], chunk["article_id"]
    out, occupied = {}, []

    def put(target, cited):
        if target != chunk["node_id"]:
            out.setdefault(target, {"target": target, "kind": "internal" if target.startswith(doc + ":") else "external",
                                    "cited_as": cited, "in_scope": target in ids})

    def emit(match):
        end = match.end()
        law = EXTERNAL.match(text, end)
        prefix = doc
        if law:
            prefix = ("L" if law[1].lower() == "legge" else "DL") + law[3]
            if prefix != "L689" or law[2] != "1981":
                prefix += "-" + law[2]
            end = law.end()
        for a in re.findall(NUM, match["article"]):
            base = f"{prefix}:Art{a}"
            for part in re.findall(NUM, match["parts"] or "") or [None]:
                put(f"{base}({part})" if part else base, text[match.start():end])
        occupied.append((match.start(), end))

    def available(match):
        return all(match.start() >= b or match.end() <= a for a, b in occupied)

    for m in REVERSE.finditer(text):
        emit(m)
    for m in FORWARD.finditer(text):
        if available(m):
            emit(m)
            following = CONTINUATION.match(text, m.end())
            while following:
                emit(following)
                following = CONTINUATION.match(text, following.end())
    for m in LOCAL.finditer(text):
        if available(m):
            for part in re.findall(NUM, m["parts"]):
                put(f"{article}({part})", m[0])
    pos = siblings.index(chunk["node_id"])
    for m in re.finditer(r"\b(primo comma|comma precedente|precedenti commi)\b", text, re.I):
        phrase = m[0].lower()
        targets = siblings[:1] if phrase == "primo comma" else siblings[:pos]
        if phrase == "comma precedente":
            targets = targets[-1:]
        for target in targets:
            put(target, m[0])
    for label, urn in chunk["act_links"].items():
        # Article-specific anchors and their law qualifiers are already represented above.
        if "~art" not in urn and not any(label in r["cited_as"] for r in out.values()):
            put(urn, label)
    return list(out.values())


def build_legal(paths):
    chunks = [c for path in sorted(paths) for c in parse_article(path)]
    articles = {}
    for c in chunks:
        articles.setdefault(c["article_id"], []).append(c["node_id"])
    ids = set(articles) | {c["node_id"] for c in chunks}
    if len(ids) != len(chunks) + len(articles):
        raise ValueError("Duplicate paragraph IDs")
    nodes, edges = [], []
    for c in chunks:
        a, nid = c["article_id"], c["node_id"]
        if nid == articles[a][0]:
            nodes.append({"id": a, "label": "Article", "props": {
                "doc_id": c["doc_id"], "title": c["article_title"], "in_scope": True}})
        nodes.append({"id": nid, "label": "Paragraph", "props": {
            "doc_id": c["doc_id"], "text": c["text_it"], "language": "it", "in_scope": True}})
        edges.append({"source": a, "target": nid, "type": "HAS_PARAGRAPH", "props": {}})
        c["refs"] = references(c, ids, articles[a])
        for ref in c["refs"]:
            edges.append({"source": nid, "target": ref["target"], "type": "REFERS_TO",
                          "props": {k: v for k, v in ref.items() if k != "target"}})
    return chunks, {"nodes": nodes, "edges": edges}
