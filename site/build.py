#!/usr/bin/env python3
"""Build the course website from the repository's own Markdown.

    python3 site/build.py          # needs mdbook on PATH; writes _site/

The Markdown stays where it is and stays readable on GitHub. This script
copies the pages listed in site/site.json into a temporary mdBook source
folder, builds it, and then adds what mdBook leaves out:

1. Links between published pages point at the site; links to anything else
   in the repository (code, data, notebooks) point at GitHub.
2. A title, meta description, canonical URL, social tags and structured
   data for every page, from site/site.json.
3. The chapter list as plain links in every page. mdBook fills its sidebar
   with JavaScript, so a crawler that does not run it would miss them.
4. sitemap.xml with real last-changed dates, and llms.txt.
5. noindex on the print page, which repeats every other page.

It exits non-zero on a missing page, an over-long title or description, or
a link in the built site that leads nowhere. Standard library only.
"""
import glob
import html
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
OUT = os.path.join(ROOT, "_site")
WORK = os.path.join(ROOT, "_site_src")
CFG = json.load(open(os.path.join(SITE, "site.json"), encoding="utf-8"))
BASE = CFG["base_url"]
REPO = "https://github.com/" + CFG["repo"]
AUTHOR = {"@type": "Person", "name": CFG["author"], "url": CFG["author_url"]}
PAGES = [p for s in CFG["sections"] for p in s["pages"]]
TITLE_MAX, DESC_MAX = 60, 160
NOINDEX = {"print.html", "404.html", "toc.html"}

problems = []


def out_md(src):
    """README.md -> index.md, so a folder's page is that folder's index."""
    head, name = os.path.split(src)
    return os.path.join(head, "index.md" if name == "README.md" else name)


OUT_OF = {p["src"]: out_md(p["src"]) for p in PAGES}


def fix_link(src, target):
    """A relative link in `src`, rewritten for the site."""
    if re.match(r"[a-z][a-z0-9+.-]*:|#|//", target, re.I):
        return target
    path, _, frag = target.partition("#")
    frag = "#" + frag if frag else ""
    full = os.path.normpath(os.path.join(os.path.dirname(src), path))
    on_disk = os.path.join(ROOT, full)
    if not os.path.exists(on_disk):
        problems.append(f"{src}: link to missing file {target}")
        return target
    readme = os.path.normpath(os.path.join(full, "README.md"))
    page = full if full in OUT_OF else readme if readme in OUT_OF else None
    if page:
        return os.path.relpath(OUT_OF[page], os.path.dirname(OUT_OF[src]) or ".") + frag
    kind = "tree" if os.path.isdir(on_disk) else "blob"
    return f"{REPO}/{kind}/main/{full}{frag}"


FENCE = re.compile(r"^(\s*)(```+|~~~+)")
MD_LINK = re.compile(r"(\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
HTML_LINK = re.compile(r"(\b(?:href|src)=\")([^\"]+)(\")")


def convert(src, text):
    """Rewrite links outside code blocks."""
    out, fence = [], None
    for line in text.split("\n"):
        m = FENCE.match(line)
        if m and fence is None:
            fence = m.group(2)
        elif m and m.group(2).startswith(fence) and line.strip() == m.group(2):
            fence = None
        elif fence is None:
            for pattern in (MD_LINK, HTML_LINK):
                line = pattern.sub(
                    lambda k: k.group(1) + fix_link(src, k.group(2)) + k.group(3), line)
        out.append(line)
    return "\n".join(out)


def write_source():
    shutil.rmtree(WORK, ignore_errors=True)
    summary = ["# Summary", ""]
    for section in CFG["sections"]:
        if section.get("name"):
            summary += ["", f"# {section['name']}", ""]
        for p in section["pages"]:
            src = os.path.join(ROOT, p["src"])
            if not os.path.exists(src):
                sys.exit(f"site.json lists {p['src']}, which does not exist")
            dest = os.path.join(WORK, "src", OUT_OF[p["src"]])
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            text = open(src, encoding="utf-8").read()
            open(dest, "w", encoding="utf-8").write(convert(p["src"], text))
            bullet = "- " if section.get("name") else ""
            summary.append(f"{bullet}[{p['nav']}]({OUT_OF[p['src']]})")
    open(os.path.join(WORK, "src", "SUMMARY.md"), "w", encoding="utf-8").write(
        "\n".join(summary) + "\n")
    theme = os.path.join(WORK, "theme")
    os.makedirs(theme)
    for name in ("custom.css", "mermaid.js"):
        shutil.copy(os.path.join(SITE, name), theme)
    path = "/" + BASE.split("://", 1)[1].split("/", 1)[1]
    quoted = {k: json.dumps(CFG[k], ensure_ascii=False) for k in ("title", "description", "author")}
    open(os.path.join(WORK, "book.toml"), "w", encoding="utf-8").write(f"""[book]
title = {quoted["title"]}
description = {quoted["description"]}
authors = [{quoted["author"]}]
language = "en"

[build]
create-missing = false

[output.html]
additional-css = ["theme/custom.css"]
additional-js = ["theme/mermaid.js"]
default-theme = "rust"
preferred-dark-theme = "navy"
git-repository-url = "{REPO}"
edit-url-template = "{REPO}/edit/main/{{path}}"
site-url = "{path}"
no-section-label = true

[output.html.search]
limit-results = 30
use-boolean-and = true
""")


def lastmod(src):
    return subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%cI", "--", src],
                          capture_output=True, text=True, check=False).stdout.strip()


def attr(s):
    return html.escape(s, quote=True)


def head_tags(page, url, modified):
    home = page is PAGES[0]
    tags = [f'<link rel="canonical" href="{attr(url)}">',
            f'<meta name="author" content="{attr(CFG["author"])}">',
            f'<meta property="og:type" content="{"website" if home else "article"}">',
            f'<meta property="og:site_name" content="{attr(CFG["title"])}">',
            f'<meta property="og:title" content="{attr(page["title"])}">',
            f'<meta property="og:description" content="{attr(page["description"])}">',
            f'<meta property="og:url" content="{attr(url)}">',
            '<meta name="twitter:card" content="summary">']
    course = {"@type": "Course", "@id": BASE + "#course", "name": CFG["title"], "url": BASE,
              "description": CFG["description"], "provider": AUTHOR, "author": AUTHOR,
              "inLanguage": "en", "isAccessibleForFree": True}
    if home:
        graph = [course]
    else:
        article = {"@type": ["TechArticle", "LearningResource"], "headline": page["title"],
                   "description": page["description"], "url": url, "mainEntityOfPage": url,
                   "author": AUTHOR, "inLanguage": "en", "isAccessibleForFree": True,
                   "isPartOf": {"@id": BASE + "#course"}}
        if modified:
            article["dateModified"] = modified
        crumbs = [{"@type": "ListItem", "position": 1, "name": CFG["title"], "item": BASE},
                  {"@type": "ListItem", "position": 2, "name": page["nav"], "item": url}]
        graph = [article, {"@type": "BreadcrumbList", "itemListElement": crumbs}]
    ld = json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False)
    tags.append('<script type="application/ld+json">' + ld.replace("</", "<\\/") + "</script>")
    if CFG.get("goatcounter"):
        tags.append(f'<script data-goatcounter="https://{CFG["goatcounter"]}.goatcounter.com/count" '
                    'async src="https://gc.zgo.at/count.js"></script>')
    return "\n        ".join(tags)


def replace_once(rel, doc, pattern, new):
    doc, n = re.subn(pattern, lambda _: new, doc, flags=re.S)
    if n != 1:
        sys.exit(f"{rel}: expected one match for {pattern!r}, found {n}; has mdBook's page changed?")
    return doc


def finish():
    toc_doc = open(os.path.join(OUT, "toc.html"), encoding="utf-8").read()
    toc = re.search(r'<ol class="chapter">.*</ol>', toc_doc, re.S).group(0)
    toc = toc.replace(' target="_parent"', "")
    for name in NOINDEX:
        path = os.path.join(OUT, name)
        doc = open(path, encoding="utf-8").read()
        doc = doc.replace("<head>", '<head>\n        <meta name="robots" content="noindex, follow">', 1)
        open(path, "w", encoding="utf-8").write(doc)
    rows, listing = [], []
    for page in PAGES:
        rel = OUT_OF[page["src"]][:-3] + ".html"
        url = BASE + ("" if rel == "index.html" else rel)
        modified = lastmod(page["src"])
        path = os.path.join(OUT, rel)
        doc = open(path, encoding="utf-8").read()
        doc = replace_once(rel, doc, r"<title>.*?</title>", f"<title>{attr(page['title'])}</title>")
        doc = replace_once(rel, doc, r'<meta name="description" content="[^"]*">',
                           f'<meta name="description" content="{attr(page["description"])}">\n        '
                           + head_tags(page, url, modified))
        # The static list sits beside mdBook's sidebar element, not inside it:
        # toc.js fills that element as soon as it opens, so links placed inside
        # would show twice. With JavaScript on, the copy removes itself.
        links = re.sub(r'href="(?!https?:|#)', 'href="' + "../" * rel.count("/"), toc)
        doc = replace_once(rel, doc, r'<noscript>\s*<iframe class="sidebar-iframe-outer".*?</noscript>',
                           f'<div id="static-toc" class="sidebar-scrollbox">{links}</div>\n            '
                           '<script>document.getElementById("static-toc").remove();</script>')
        doc = doc.replace(f"{REPO}/edit/main/src/{OUT_OF[page['src']]}", f"{REPO}/edit/main/{page['src']}")
        doc = doc.replace(f"{REPO}/edit/main/{OUT_OF[page['src']]}", f"{REPO}/edit/main/{page['src']}")
        open(path, "w", encoding="utf-8").write(doc)
        rows.append(f"  <url><loc>{html.escape(url)}</loc>"
                    + (f"<lastmod>{modified[:10]}</lastmod>" if modified else "") + "</url>")
        listing.append(f"- [{page['title']}]({url}): {page['description']}")
    open(os.path.join(OUT, "sitemap.xml"), "w", encoding="utf-8").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "\n".join(rows) + "\n</urlset>\n")
    open(os.path.join(OUT, "llms.txt"), "w", encoding="utf-8").write(
        f"# {CFG['title']}\n\n> {CFG['description']}\n\nAuthor: {CFG['author']}. Source: {REPO}\n\n"
        "## Pages\n\n" + "\n".join(listing) + "\n")


def check_metadata():
    # A module added to the repository but not to site.json would be missing
    # from the website without anyone noticing.
    for pattern in CFG["must_list"]:
        for path in glob.glob(os.path.join(ROOT, pattern)):
            src = os.path.relpath(path, ROOT)
            if src not in OUT_OF and src not in CFG.get("leave_out", []):
                problems.append(f"{src} is not in site/site.json")
    for field in ("title", "description", "src"):
        seen = [p[field] for p in PAGES]
        for value in {v for v in seen if seen.count(v) > 1}:
            problems.append(f"site.json: {field} used twice: {value}")
    for p in PAGES:
        if len(p["title"]) > TITLE_MAX:
            problems.append(f"{p['src']}: title is {len(p['title'])} characters (max {TITLE_MAX})")
        if len(p["description"]) > DESC_MAX:
            problems.append(f"{p['src']}: description is {len(p['description'])} characters (max {DESC_MAX})")


def check_links():
    docs = {}
    for p in PAGES:
        rel = OUT_OF[p["src"]][:-3] + ".html"
        docs[rel] = open(os.path.join(OUT, rel), encoding="utf-8").read()
    ids = {rel: set(re.findall(r'\bid="([^"]+)"', doc)) for rel, doc in docs.items()}
    for rel, doc in docs.items():
        for href in re.findall(r'<a [^>]*?href="([^"]*)"', doc):
            href = html.unescape(href)
            if re.match(r"[a-z][a-z0-9+.-]*:|//", href, re.I):
                continue
            path, _, frag = href.partition("#")
            target = os.path.normpath(os.path.join(os.path.dirname(rel), path)) if path else rel
            if not os.path.exists(os.path.join(OUT, target)):
                problems.append(f"{rel}: dead link {href}")
            elif frag and target in ids and frag not in ids[target]:
                problems.append(f"{rel}: no heading for {href}")


def main():
    check_metadata()
    write_source()
    shutil.rmtree(OUT, ignore_errors=True)
    subprocess.run(["mdbook", "build", WORK, "-d", OUT], check=True)
    finish()
    check_links()
    shutil.rmtree(WORK, ignore_errors=True)
    if problems:
        sys.exit("\n".join(sorted(set(problems))) + f"\nsite: {len(set(problems))} problem(s)")
    print(f"site: {len(PAGES)} pages in _site/")


if __name__ == "__main__":
    main()
