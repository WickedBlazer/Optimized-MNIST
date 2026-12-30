"""Optional self-contained companion to GUIDE.md. Build with Pandoc 3."""

import base64
import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = "https://github.com/WickedBlazer/Optimized-MNIST/blob/main/collective/"
CSS = """
*{box-sizing:border-box}
html{background:#f9f8f3;color:#152d36;scroll-padding-top:2rem}
body{max-width:980px;margin:0 auto;padding:clamp(14px,5vw,50px);font:clamp(18px,2vw,21px)/1.6 Georgia,serif}
a{color:#00685e;text-underline-offset:.19em;text-decoration-thickness:1px}
h1,h2,h3{line-height:1.1;font-weight:normal;letter-spacing:-.03em;text-wrap:balance}
h1{font-size:clamp(36px,7vw,72px);margin:28px 0;max-width:18ch}
h2{font-size:clamp(29px,5vw,42px);margin-top:2.2em;padding-top:28px;border-top:1px solid #bac6c5}
h2:before{counter-increment:chapter;content:counter(chapter,decimal-leading-zero);font:bold .52em/1 system-ui;color:#007267;display:block;margin-bottom:18px}
h3{font-size:1.4em;margin-top:1.7em}
p,ol{max-width:67ch}
li{margin-bottom:1em}
li::marker{color:#007267;font-weight:bold}
body{counter-reset:chapter}
header{border-top:6px solid #152d36;padding-top:18px}
header,nav,aside,footer{font:15px/1.55 system-ui,sans-serif}
header{font-weight:700;color:#00685e;letter-spacing:.12em;text-transform:uppercase}
nav{display:flex;flex-wrap:wrap;gap:7px 20px;padding:12px 0 18px;border-bottom:1px solid #bac6c5}
nav a{font-weight:650}
strong{color:#103c41}
img{max-width:100%;height:auto;display:block;margin:0 auto}
figure{margin:32px auto;background:white;padding:clamp(6px,2vw,19px);border:1px solid #e2eae8}
figcaption{color:#496271;font:15px/1.48 system-ui,sans-serif;padding:16px 6px 2px}
math{font-family:"STIX Two Math","Cambria Math",math}
math[display=block]{padding:12px 0;text-align:left;overflow-x:auto}
aside{padding:20px 24px;margin:28px 0;background:#e3efeb;font-size:17px;color:#163d42;border-left:4px solid #007267}
iframe{display:block;width:100%;background:#f6f4ed;border:1px solid #becbc8;min-height:580px}
footer{border-top:2px solid #152d36;padding:22px 0;margin-top:60px}
@media(max-width:600px){li{padding-left:0}ol{padding-left:1.2em}figure{margin-left:-9px;margin-right:-9px}math{font-size:.92em}aside{padding:14px}}
@media print{iframe,nav,#play{display:none}h2,h3{break-after:avoid}figure{break-inside:avoid}body{font-size:12pt}img{max-height:70vh}}
"""


def figure(filename, description):
    data = base64.b64encode((HERE / filename).read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(description)}"><figcaption>{html.escape(description)}</figcaption></figure>'


def movable():
    # The demo is bundled, with the same fixed classifier and initialized edit.
    child = (
        (HERE / "experiment.html")
        .read_text()
        .replace(
            "</body>",
            """<script>
    new ResizeObserver(()=>parent.postMessage({height:document.body.offsetHeight},"*")).observe(document.body)
    </script></body>""",
        )
    )
    return f"""<h3 id="play">Try the erasure</h3>
    <iframe title="Move the eraser on the handwritten nine" sandbox="allow-scripts" height="1100" srcdoc="{html.escape(child, quote=True)}"></iframe>
    <script>const demo=document.querySelector("iframe");
    window.addEventListener("message", e => {{
       if(e.source===demo.contentWindow && Number.isFinite(e.data?.height))
           demo.height=Math.max(590,Math.min(4000,Math.ceil(e.data.height)+6));
    }});</script>"""


def main():
    raw = (HERE / "GUIDE.md").read_text().split("\n", 1)[1]
    # Resolve links to the longer technical appendices and keep the reader offline.
    raw = raw.replace("](experiment.html)", "](#play)")
    raw = re.sub(r"\]\(([-\w/]+\.md)\)", lambda m: "](" + REMOTE + m[1] + ")", raw)
    raw = raw.replace(
        "## What makes the letters work together?",
        "DEMOHERE\n\n## What makes the letters work together?",
    )
    raw = raw.replace(
        "## Five questions worth asking", "MIXHERE\n\n## Five questions worth asking"
    )
    raw = raw.replace(
        "## How can one tiny stroke reveal",
        "COSTHERE\n\n## How can one tiny stroke reveal",
    )
    article = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "html5", "--mathml", "--wrap=none"],
        input=raw,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    for f in re.findall('src="([^"]*\\.png)"', article):
        img = figure(f, "")
        article = article.replace(
            'src="' + f + '"', 'src="' + img.split('src="', 1)[1].split('"', 1)[0] + '"'
        )
    anchors = re.findall(r'<h2 id="([^"]+)">', article)
    labels = [
        "One 7",
        "Redundancy",
        "Recovery",
        "Stroke edits",
        "Cooperation",
        "Questions",
    ]
    nav = "".join(
        f'<a href="#{slug}">{label}</a>'
        for slug, label in zip(anchors, labels, strict=True)
    )
    article = article.replace("<p>DEMOHERE</p>", movable())
    article = article.replace(
        "<p>COSTHERE</p>",
        figure(
            "layout/cost.png",
            "After 190 refits the three-direction layouts averaged 7.151% error and the repeats 7.514%. The gain concerns layout families. No specific rotation clearly won.",
        ),
    )
    article = article.replace(
        "<p>MIXHERE</p>",
        figure(
            "mix.png",
            "On 50,000 additional digits, full covariance helped by 6.30 percentage points. Mixing same-label frequencies reversed the advantage. The mixed internal states require labels to build.",
        ),
    )
    title = "What do 54 letters know about handwriting?"
    result = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><header>Inside a 147-byte classifier &nbsp; / &nbsp; MNIST</header>
<h1>{title}</h1>
<nav aria-label="Chapters">{nav}<a href="#play">Try the cut</a></nav>
<aside>In Solstice’s variant of Miles Cranmer’s program, moving a three-pixel bar can reveal the entire score function. Even knowing that function exactly leaves a question about erasing one letter.</aside>
<main>{article}</main>
<footer>Based on <a href="https://x.com/MilesCranmer/status/2137236204248764563">Miles Cranmer</a>,
<a href="https://x.com/SolsticeEm73365/status/2137307196853739661">Solstice</a> and
<a href="https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py">Philip Mocz</a>.
MNIST artwork adapted under <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>.
<a href="{REMOTE}README.md">Methods, data provenance and limitations</a>.
Images and the interactive experiment work offline. Reference links open online.</footer>
</body></html>"""
    assert result.count("data:image/png;base64,") == 6 and "HERE</p>" not in result
    assert result.count("<iframe") == 1 and "<math" in result
    (HERE / "reader.html").write_text(result)


if __name__ == "__main__":
    main()
