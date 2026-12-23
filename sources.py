"""Evidence sources for the rescue step. Fixed public APIs only, cached on disk, with each server's back-off respected.
Every passage carries its link and licence so the page can credit it."""
import hashlib, html, json, os, re, threading, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import ROOT
CACHE = ROOT / "data" / "web_cache"; CACHE.mkdir(parents=True, exist_ok=True)
UA = "hallucination-demo/0.1 (local research prototype)"
MAXWAIT = float(os.environ.get("SOURCE_MAXWAIT", 12))      # a live page gives up quickly, a test run may wait politely
GAP = {"en.wikipedia.org": 2.5, "api.stackexchange.com": .3, "api.github.com": 6.5, "export.arxiv.org": 3.0}   # seconds between calls
_lock, _next = threading.Lock(), {}
Q = urllib.parse.quote

class SourceError(Exception): pass

def get(url, kind="json", ttl=7 * 86400, tries=4):
    """Retries a dropped connection once. After a 429 it waits as long as the server asked, then tries again."""
    for k in range(tries):
        try: return _get(url, kind, ttl)
        except SourceError as e:
            if k == tries - 1 or not (str(e).endswith(" 429") or (k == 0 and not re.search(r"\d{3}$|wait", str(e)))): raise

def _get(url, kind, ttl):
    f = CACHE / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")
    if f.exists() and time.time() - f.stat().st_mtime < ttl: d = json.loads(f.read_text("utf-8")); return d["v"]
    host = urllib.parse.urlsplit(url).netloc
    with _lock:
        now = time.time(); at = max(now, _next.get(host, 0))
        if at - now > MAXWAIT: raise SourceError(f"{host} asked us to wait")
        _next[host] = at + GAP.get(host, .15)
    time.sleep(max(0, at - now))
    try:
        rq = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(rq, timeout=8) as r:
            b = r.read(4_000_000)
            if r.headers.get("Content-Encoding") == "gzip": import gzip; b = gzip.decompress(b)
    except urllib.error.HTTPError as e:
        if e.code == 404: v = None; f.write_text(json.dumps(dict(v=None))); return v
        if e.code in (403, 429, 503): 
            with _lock: _next[host] = max(_next.get(host, 0), time.time() + 1 + float(e.headers.get("Retry-After") or 60))
        raise SourceError(f"{host} {e.code}")
    except Exception as e: raise SourceError(f"{host} {type(e).__name__}")
    v = json.loads(b) if kind == "json" else b.decode("utf-8", "replace")
    if isinstance(v, dict) and v.get("backoff"): _next[host] = time.time() + v["backoff"]
    f.write_text(json.dumps(dict(v=v)), "utf-8"); return v

def plain(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h or ""); h = re.sub(r"(?i)</(p|li|pre|h\d|tr|div)>|<br\s*/?>", "\n", h)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", html.unescape(re.sub(r"<[^>]+>", "", h)))).strip()
def P(source, title, url, text, licence): return dict(source=source, title=title, url=url, text=text, licence=licence)

def wikipedia(q, n=2):
    d = get(f"https://en.wikipedia.org/w/api.php?action=query&format=json&generator=search&gsrlimit={n}&gsrsearch={Q(q[:290])}&prop=extracts|info&inprop=url&explaintext=1&exlimit=1")
    pages = sorted(((d or {}).get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 9)); out = []
    for p in pages[:n]:
        t = p.get("extract")
        if not t:      # the API returns one full extract per call
            e = get(f"https://en.wikipedia.org/w/api.php?action=query&format=json&prop=extracts&explaintext=1&pageids={p['pageid']}"); t = list(e["query"]["pages"].values())[0].get("extract", "")
        out.append(P("Wikipedia", p["title"], p["fullurl"], t, "CC BY-SA 4.0"))
    return out
def stackexchange(q, n=2, site="stackoverflow"):
    d = get(f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={Q(q[:200])}&answers=1&site={site}&pagesize={n}") or {}; ids = [str(i["question_id"]) for i in d.get("items", [])]
    if not ids: return []
    A = get(f"https://api.stackexchange.com/2.3/questions/{';'.join(ids)}/answers?order=desc&sort=votes&site={site}&filter=withbody&pagesize=12") or {}; out = []
    for i in d["items"]:
        best = [a for a in A.get("items", []) if a["question_id"] == i["question_id"]][:2]
        if best: out.append(P("Stack Overflow" if site == "stackoverflow" else site, html.unescape(i["title"]), i["link"], "\n".join(plain(a["body"]) for a in best), best[0].get("content_license", "CC BY-SA")))
    return out
def pypi(name):
    d = get(f"https://pypi.org/pypi/{Q(name, safe='')}/json", ttl=86400)
    if not d: return []
    i, rel = d["info"], {v: min(f["upload_time"] for f in fs)[:10] for v, fs in d.get("releases", {}).items() if fs}; first = min(rel.items(), key=lambda z: z[1], default=("?", "?"))
    lic = i.get("license_expression") or (i.get("license") or "")[:80] or "; ".join(c.split(" :: ")[-1] for c in i.get("classifiers") or [] if c.startswith("License"))
    return [P("PyPI", i["name"], i["package_url"], f"Python package {i['name']}. Summary: {i.get('summary')}. Latest version {i['version']}, released {rel.get(i['version'], '?')}. First release {first[0]} on {first[1]}. Requires Python {i.get('requires_python')}. License: {lic}. Author: {i.get('author') or i.get('author_email')}. Dependencies: {', '.join((i.get('requires_dist') or [])[:15])}.", "package metadata")]
def npm(name):
    d = get(f"https://registry.npmjs.org/{Q(name, safe='@')}", ttl=86400)
    if not d or "dist-tags" not in d: return []
    v = d["dist-tags"].get("latest"); t = d.get("time", {}); m = d.get("versions", {}).get(v, {})
    return [P("npm", d["name"], f"https://www.npmjs.com/package/{d['name']}", f"npm package {d['name']}. Description: {d.get('description')}. Latest version {v}, published {t.get(v, '?')[:10]}. First published {t.get('created', '?')[:10]}. License: {d.get('license')}. Dependencies: {', '.join(list(m.get('dependencies') or {})[:15]) or 'none'}.", "package metadata")]
def mdn(q, n=2):
    d = get(f"https://developer.mozilla.org/api/v1/search?q={Q(q[:150])}&locale=en-US") or {}; out = []
    for x in d.get("documents", [])[:n]:
        j = get(f"https://developer.mozilla.org{x['mdn_url']}/index.json"); body = "\n".join(plain((s.get("value") or {}).get("content") or "") for s in (j or {}).get("doc", {}).get("body", []))
        out.append(P("MDN", x["title"], "https://developer.mozilla.org" + x["mdn_url"], (x.get("summary") or "") + "\n" + body, "CC BY-SA 2.5"))
    return out
def github(q, n=1):
    d = get(f"https://api.github.com/search/repositories?q={Q(q[:120])}&per_page={n}", ttl=86400) or {}; out = []
    for r in d.get("items", [])[:n]:
        rd = get(f"https://raw.githubusercontent.com/{r['full_name']}/{Q(r['default_branch'])}/README.md", "text") or ""
        out.append(P("GitHub", r["full_name"], r["html_url"], f"Repository {r['full_name']}. {r.get('description')}. Main language {r.get('language')}. Created {r['created_at'][:10]}. Stars {r['stargazers_count']}. License {(r.get('license') or {}).get('spdx_id')}. Owner {r['owner']['login']}.\n" + plain(rd)[:12000], (r.get("license") or {}).get("spdx_id") or "see repository"))
    return out
def arxiv(q, n=2):
    """Exact title phrase first, then a looser keyword search."""
    out, w = [], re.findall(r"[A-Za-z0-9-]+", q); x = ""
    for sq in ('ti:"' + " ".join(w[:12]) + '"', " AND ".join("all:" + t for t in w[:4])):
        x = get(f"https://export.arxiv.org/api/query?search_query={Q(sq, safe=':')}&max_results={n}&sortBy=relevance", "text") or ""
        if "<entry>" in x: break
    for e in re.findall(r"(?s)<entry>(.*?)</entry>", x):
        g = lambda t: plain((re.search(rf"(?s)<{t}[^>]*>(.*?)</{t}>", e) or [0, ""])[1])
        out.append(P("arXiv", g("title"), g("id"), f"Paper: {g('title')}. Authors: {', '.join(map(plain, re.findall(r'<name>(.*?)</name>', e)[:12]))}. Published {g('published')[:10]}. Abstract: {g('summary')}", "abstract, arXiv metadata CC0"))
    return out
def crossref(q, n=2):
    d = get(f"https://api.crossref.org/works?query.bibliographic={Q(q[:200])}&rows={n}&select=title,author,issued,DOI,container-title,publisher") or {}; out = []
    for i in d.get("message", {}).get("items", []):
        au = ", ".join(f"{a.get('given', '')} {a.get('family', a.get('name', ''))}".strip() for a in i.get("author", [])[:10]); t = (i.get("title") or ["?"])[0]
        out.append(P("Crossref", t, "https://doi.org/" + i["DOI"], f"Paper: {t}. Authors: {au}. Year {(i.get('issued', {}).get('date-parts') or [[None]])[0][0]}. Published in {(i.get('container-title') or ['?'])[0]}. DOI {i['DOI']}.", "metadata CC0"))
    return out
def endoflife(name):
    name = re.sub(r"[\s-]*v?\d[\d.]*.*$", "", name.lower()).strip(" -"); name = {"node.js": "nodejs", "node": "nodejs", "postgres": "postgresql", "java": "oracle-jdk", "k8s": "kubernetes", "angular.js": "angularjs"}.get(name, name)
    d = get(f"https://endoflife.date/api/{Q(name.lower(), safe='')}.json", ttl=86400)
    if not isinstance(d, list): return []
    return [P("endoflife.date", name, f"https://endoflife.date/{name.lower()}", "\n".join(f"{name} {c.get('cycle')}: released {c.get('releaseDate')}, latest {c.get('latest')} ({c.get('latestReleaseDate')}), end of life {c.get('eol')}, LTS {c.get('lts')}." for c in d[:40]), "MIT")]
def brave(q, n=4):
    """Whole-web search. Off unless the person sets their own BRAVE_API_KEY in the environment."""
    key = os.environ.get("BRAVE_API_KEY")
    if not key: return []
    rq = urllib.request.Request(f"https://api.search.brave.com/res/v1/web/search?q={Q(q[:380])}&count={n}&extra_snippets=true", headers={"X-Subscription-Token": key, "Accept": "application/json"})
    with urllib.request.urlopen(rq, timeout=12) as r: d = json.load(r)
    return [P("Web", x["title"], x["url"], plain(x.get("description", "") + " " + " ".join(x.get("extra_snippets", []))), "short excerpt") for x in d.get("web", {}).get("results", [])]

SEARCH = dict(wikipedia=wikipedia, stackoverflow=stackexchange, mdn=mdn, github=github, arxiv=arxiv, crossref=crossref, web=brave)
LOOKUP = dict(pypi=pypi, npm=npm, endoflife=endoflife)
def gather(plan):
    """plan: list of (source, query). Runs in parallel. One failing source never blocks the others."""
    def one(z):
        s, q = z
        try: return s, (SEARCH.get(s) or LOOKUP[s])(q), None
        except Exception as e: return s, [], f"{type(e).__name__}: {e}"[:120]
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(one, plan))
    return [p for _, ps, _ in R for p in ps if p["text"]], {s: e for s, _, e in R if e}
if __name__ == "__main__":
    t = time.time(); ps, err = gather([("wikipedia", "Manhattan Murder Mystery film director"), ("stackoverflow", "python dict insertion order guaranteed"), ("pypi", "requests"), ("npm", "express"), ("mdn", "Array.prototype.at"), ("github", "fastapi"), ("arxiv", "attention is all you need transformer"), ("crossref", "Long Short-Term Memory Hochreiter"), ("endoflife", "python"), ("pypi", "thispackagedoesnotexist12345")])
    for p in ps: print(f"[{p['source']}] {p['title'][:60]} | {len(p['text'])} chars | {p['licence']} | {p['text'][:110]!r}")
    print("errors:", err, f"{time.time()-t:.1f}s")
