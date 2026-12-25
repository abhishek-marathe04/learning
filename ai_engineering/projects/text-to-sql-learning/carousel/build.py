"""Build the LinkedIn carousel: numbers.json + training history -> carousel.html -> carousel.pdf
Run:  python3 carousel/build.py"""
import json, pathlib, subprocess
HERE = pathlib.Path(__file__).resolve().parent
N = json.loads((HERE / "numbers.json").read_text())
FROZEN = HERE.parent / "frozen"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
RED, BLUE, INK, MUTED, GRID = "#C8322B", "#2A5BD7", "#14213D", "#56617A", "#DDE2EC"
run1 = json.loads((FROZEN / "stage7_history.json").read_text())
run2 = json.loads((FROZEN / "stage7_history_run2.json").read_text())

# ---------- charts ----------
def line(pts, color):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>'

def text(x, y, s, anchor="start", fill=MUTED, weight=500, size=28):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" font-size="{size}">{s}</text>'

def frame(W, H, L, R, T, B, xs, ys, xlim, ylim, xfmt=str, yfmt=str):
    X = lambda v: L + (v - xlim[0]) / (xlim[1] - xlim[0]) * (W - L - R)
    Y = lambda v: H - B - (v - ylim[0]) / (ylim[1] - ylim[0]) * (H - T - B)
    g = "".join(f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="2"/>' + text(L-14, Y(v)+10, yfmt(v), "end") for v in ys)
    g += "".join(text(X(v), H-B+42, xfmt(v), "middle") for v in xs)
    return X, Y, g

def loss_chart():
    W, H = 936, 318
    X, Y, g = frame(W, H, 70, 20, 24, 50, [960, 980, 1000, 1020, 1040], [0, .5, 1], (950, 1050), (0, 1.3), lambda v: f"{v:,}")
    pts = lambda run: [(X(s), Y(l)) for s, l in run["train"] if 950 <= s <= 1050]
    peak = dict(run1["train"])[988]
    return (f'<svg viewBox="0 0 {W} {H}">{g}{line(pts(run1), RED)}{line(pts(run2), BLUE)}'
            f'<circle cx="{X(988):.1f}" cy="{Y(peak):.1f}" r="9" fill="{RED}" stroke="#fff" stroke-width="4"/>'
            + text(X(988)+22, Y(peak)+12, f"step 988: loss {peak:.2f}", fill=INK, weight=700, size=30) + "</svg>")

def dev_chart():
    W, H = 936, 318
    X, Y, g = frame(W, H, 90, 110, 24, 50, [0, 500, 1000, 1500, 2000], [40, 60, 80], (0, 2000), (36, 84), lambda v: f"{v:,}", lambda v: f"{v}%")
    a = run1["dev_em"]; b = [a[0]] + run2["dev_em"]          # step 0 is the same untrained model
    out = g
    for d, c in ((a, RED), (b, BLUE)):
        p = [(X(s), Y(v)) for s, v in d]
        out += line(p, c) + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{c}" stroke="#fff" stroke-width="4"/>' for x, y in p)
    out += text(X(1000)+22, Y(44)+12, "44%", fill=INK, weight=700, size=30)
    out += text(X(1500), Y(75.5)-22, "75.5%", "middle", INK, 700, 30)
    out += text(X(2000)+18, Y(75)+2, "75%", fill=INK, weight=700, size=30) + text(X(2000)+18, Y(71)+22, "71%", fill=INK, weight=700, size=30)
    return f'<svg viewBox="0 0 {W} {H}">{out}</svg>'

# ---------- slides ----------
BAD, OK = '<b class="bad">✗</b>', '<b class="ok">✓</b>'
stages = [("Know the data", "splits made, leakage checked"), ("Eval harness", "gold answers score 100%"),
          ("Baseline", "the “before” number exists"), ("Training examples", "only the SQL is graded"),
          ("Overfit one batch", "8 rows memorised word for word"), ("LoRA by hand", "same output as base, before training"),
          ("Real run", "score climbs, and I can explain it"), ("Error analysis", "top 3 failure types named"),
          ("Library version", "peft matches my numbers"), ("Write-up", "someone else can reproduce it")]
ladder = "".join(f'<li class="{"done" if i <= 8 else "open"}"><i>{i}</i><b>{s}</b><span>{d}</span><em>{"✓" if i <= 8 else ""}</em></li>' for i, (s, d) in enumerate(stages, 1))

def mat(rows, cls=""):
    n = len(rows[0])
    return f'<div class="mat {cls}" style="grid-template-columns:repeat({n},62px)">' + "".join(f"<span>{v}</span>" for r in rows for v in r) + "</div>"
rank = (mat([[3,0,1,2],[6,0,2,4],[0,0,0,0],[3,0,1,2]]) + "<u>=</u>" + mat([[1],[2],[0],[1]], "a") + "<u>×</u>" + mat([[3,0,1,2]], "a"))

def card(n, q, bad, good, why):
    return (f'<div class="ba"><p class="q">“{q}”</p><div class="sql no"><h4>{BAD} Before</h4><code>{bad}</code></div>'
            f'<div class="sql yes"><h4>{OK} After</h4><code>{good}</code></div><p class="why">{why}</p></div>')

def bug(t, s, c):
    return f'<div class="bug"><h3>{t}</h3><p>{s}</p><p class="fix">{c}</p></div>'

wrong = [("Batch size 8 on 6,000 rows is 500 steps", "750 steps"),
         ("More steps need more GPU memory", "Batch size sets the memory. Steps only cost time"),
         ("LoRA rank 8 → 32, same alpha: half the update", "About the same size. Scale ÷4, terms ×4"),
         ("With clipping, run 2 matches run 1 until the spike", "Different from step 2. Step 1 was already clipped"),
         ("Quote-style errors will shrink most", "They shrank least. The scorer was the problem")]
wrongrows = "".join(f"<tr><td>{BAD}{a}</td><td>{OK}{b}</td></tr>" for a, b in wrong)

def score(label, k):
    b, a = N[k+"_before"], N[k+"_after"]
    return f'<tr class="{k}"><td>{label}</td><td>{b:.1f}%</td><td>{a:.1f}%</td></tr>'

slides = [
f'''<section class="dark hook"><h1>I spent 4 weeks learning LLM fine-tuning by building it by hand.</h1>
<p class="lead">Claude was my tutor. I wrote the core pieces myself: no Trainer, no peft.</p>
<div class="big"><div><s>{N["exec_before"]:.0f}%</s><small>before</small></div><u>→</u><div><strong>{N["exec_after"]:.0f}%</strong><small>after</small></div></div>
<p class="sub">Qwen2.5-0.5B on text-to-SQL. Share of questions where the query returns the right rows, {N["eval_set"]}.</p></section>''',
f'''<section><h2>First I asked for a plan, where every stage has a “done when”</h2><ol class="ladder">{ladder}</ol>
<p class="foot">The order matters. You can’t judge a model before you trust your scorer.</p></section>''',
'''<section><h2>Five rules kept it learning, not copying</h2><ol class="rules">
<li><b>Predict before you run.</b><span>Write down what you expect, then compare.</span></li>
<li><b>By hand once, then the library.</b><span>LoRA layers and a plain PyTorch loop first.</span></li>
<li><b>Claude does plumbing, I write the core.</b><span>Then Claude reviews my code.</span></li>
<li><b>Understand every line.</b><span>Including the ones Claude wrote.</span></li>
<li><b>Test the tests.</b><span>Break each check on purpose to prove it can fail.</span></li></ol></section>''',
f'''<section><h2>What one stage looked like</h2><ol class="loop"><li>Claude sets up the steps and a skeleton</li><li><b>I keep asking until I get it</b></li>
<li>I write the core piece, Claude reviews it</li><li>I write my predictions, then run it</li><li>Everything goes into a notes file</li></ol>
<div class="ex"><h3>Stage 6: why is LoRA so small?</h3><div class="rank">{rank}</div>
<p>16 numbers stored as 8. That is rank 1. LoRA adds rank-8 updates like this, so I trained <b>0.22%</b> of the model’s parameters.</p></div></section>''',
f'''<section><h2>Being wrong on paper taught me the most</h2><table class="wrong"><thead><tr><th>What I said first</th><th>What was true</th></tr></thead><tbody>{wrongrows}</tbody></table>
<p class="foot">A wrong answer you committed to sticks. A right answer you only read doesn’t.</p></section>''',
f'''<section><h2>The worst bugs didn’t crash</h2><div class="bugs">
{bug("My dev-loss function froze the model", "I set <code>requires_grad = False</code>, which is permanent. The loss still printed fine.", "Use <code>torch.no_grad()</code>, and assert the trainable count.")}
{bug("A wrong label mask still trains", "Off by one, the loss falls anyway and the model learns the wrong thing.", "I broke the mask code 5 ways. The checks caught all 5.")}
{bug("My LoRA weights started 100× too big", "Invisible at step 0: the other LoRA matrix starts at zero and hides it.", "Caught in Claude’s review, before any training.")}
{bug("Claude’s scorer had a bug too", "It missed a <code>$</code> in a column name, so a wrong answer looked like a match.", "Found by testing the scorer before trusting it.")}
</div></section>''',
f'''<section><h2>Before and after training</h2>
{card(26, "What is the population density in the Brighton area?", "SELECT T1.density<br>FROM table_140297_1 AS T1<br><mark>JOIN ` Brighton ` AS T2</mark> ON …", 'SELECT density<br>FROM table_140297_1<br>WHERE principal_town = "Brighton"', "It had invented a table called Brighton.")}
{card(35, "List the states that have entry times of 49years, 29days", "… WHERE time_since_entry = <mark>49</mark><br>OR time_since_entry = <mark>29</mark>", '… WHERE time_since_entry<br>= "49years, 29days"', "It had split one value into two numbers.")}
</section>''',
f'''<section><h2>At step 988 my model broke. One line fixed it</h2>
<div class="legend"><span><i style="background:{RED}"></i>Run 1</span><span><i style="background:{BLUE}"></i>Run 2, with gradient clipping</span></div>
<h3 class="ct">Training loss, steps 950 to 1,050</h3>{loss_chart()}
<h3 class="ct">Exact match on 200 dev questions, by step</h3>{dev_chart()}
<p class="foot">Likely cause: a hard batch at 986, carried on by momentum.</p><code class="one">clip_grad_norm_(params, max_norm=1.0)</code></section>''',
f'''<section><h2>43% of the “errors” I read weren’t the model’s fault</h2>
<table class="score"><thead><tr><th></th><th>Before</th><th>After</th></tr></thead><tbody>
{score("Returns the right rows", "exec")}{score("Matches the text exactly", "exact")}{score("Runs without error", "runs")}</tbody></table>
<p class="cav">{N["eval_set"][0].upper()+N["eval_set"][1:]}. {N["caveat"]}</p>
<h3 class="ct">30 text mismatches from the dev set, read by hand</h3>
<div class="bar"><div style="flex:17;background:{INK}">17</div><div style="flex:8;background:{BLUE}">8</div><div style="flex:5;background:#8A94A9;color:#0d1526">5</div></div>
<div class="legend sm"><span><i style="background:{INK}"></i>Model wrong</span><span><i style="background:{BLUE}"></i>Scorer too strict</span><span><i style="background:#8A94A9"></i>Bad reference answer</span></div>
<p class="foot"><code>rank = 3</code> and <code>rank = "3"</code> return the same rows here, so the new scorer compares results. It matched all 30 of my labels.</p></section>''',
'''<section class="dark"><h2>What I’d tell another engineer</h2><ol class="rules">
<li><b>Ask for the plan first.</b><span>With a “done when” for every stage.</span></li>
<li><b>Make the AI explain, not just write.</b><span>The long conversations were the learning.</span></li>
<li><b>Write the core yourself.</b><span>Commit to predictions before you run it.</span></li>
<li><b>Trust checks, not anyone’s code.</b><span>Not mine, and not Claude’s.</span></li></ol>
<p class="ask">Have you used AI as a tutor rather than a code generator? What worked?</p>
<p class="sub">Next: the same thing with peft, then a 1.5B model. Links in the comments.</p></section>''']

CSS = f'''@page{{size:1080px 1344px;margin:0}}*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:"Avenir Next",Avenir,"Segoe UI",sans-serif;color:{INK};-webkit-print-color-adjust:exact;print-color-adjust:exact;font-variant-numeric:lining-nums}}
section{{width:1080px;height:1344px;padding:80px 72px 100px;position:relative;background:#fff;page-break-after:always;overflow:hidden;display:flex;flex-direction:column}}
section:last-of-type{{page-break-after:auto}}
.pg{{position:absolute;right:72px;bottom:40px;font-size:28px;font-weight:600;color:{MUTED}}}.dark .pg{{color:#A9B6D3}}
h1{{font-size:98px;line-height:1.06;font-weight:700;letter-spacing:-2px;text-wrap:balance}}
h2{{font-size:64px;line-height:1.1;font-weight:700;letter-spacing:-1px;margin-bottom:44px;text-wrap:balance}}
h3{{font-size:36px;font-weight:700;line-height:1.2}}ol{{list-style:none}}
code{{font-family:"JetBrains Mono",Menlo,monospace;font-size:.88em}}
.dark{{background:{INK};color:#fff}}.dark .sub{{color:#C3CDE3}}.sub{{font-size:34px;line-height:1.4}}
.foot{{font-size:34px;line-height:1.35;margin-top:auto;font-weight:500}}.ok{{color:#14804A}}.bad{{color:{RED}}}
.hook{{justify-content:space-between;padding-bottom:130px}}.lead{{font-size:44px;line-height:1.35;color:#DCE4F5}}
.big{{display:flex;align-items:flex-end;gap:30px}}.big div{{display:flex;flex-direction:column}}.big s{{text-decoration:none;font-size:96px;font-weight:600;color:#A9B6D3;line-height:1}}
.big strong{{font-size:162px;line-height:.9;letter-spacing:-5px}}.big u{{text-decoration:none;font-size:90px;line-height:1;padding-bottom:42px;color:#A9B6D3}}.big small{{font-size:34px;margin-top:14px;color:#C3CDE3}}
.ladder li{{display:grid;grid-template-columns:62px 330px 1fr 40px;align-items:center;height:84px;border-top:2px solid {GRID};font-size:32px}}
.ladder i{{font-style:normal;font-weight:700;color:{BLUE}}}.ladder span{{color:{MUTED};font-size:29px}}.ladder em{{font-style:normal;color:#14804A;font-weight:700;font-size:38px}}
.ladder .open b,.ladder .open i{{color:{MUTED};font-weight:500}}
.rules{{counter-reset:r;display:flex;flex-direction:column;justify-content:space-between;flex:1;padding-bottom:30px}}.rules li{{counter-increment:r;display:grid;grid-template-columns:92px 1fr;row-gap:8px}}
.rules li:before{{content:counter(r);font-size:76px;line-height:.9;font-weight:700;color:{BLUE};grid-row:span 2}}.dark .rules li:before{{color:#8FB0FF}}
.rules b{{font-size:44px;line-height:1.15}}.rules span{{font-size:36px;color:{MUTED};line-height:1.3}}.dark .rules span{{color:#C3CDE3}}.dark .rules{{flex:0 1 auto;gap:62px;padding:0}}
.ask{{font-size:46px;font-weight:700;line-height:1.25;margin-top:auto;margin-bottom:28px}}.dark .sub{{padding-right:90px}}
.loop{{counter-reset:l}}.loop li{{counter-increment:l;font-size:40px;line-height:1.2;padding:15px 0 15px 66px;position:relative}}.loop li:before{{content:counter(l);position:absolute;left:0;font-weight:700;color:{BLUE}}}
.ex{{margin-top:auto;background:#EEF2FB;border-radius:20px;padding:40px 44px;margin-bottom:20px}}.ex p{{font-size:34px;line-height:1.4}}.rank{{display:flex;align-items:center;gap:26px;margin:30px 0}}.rank u{{text-decoration:none;font-size:48px}}
.mat{{display:grid;gap:5px}}.mat span{{height:54px;background:#fff;display:flex;align-items:center;justify-content:center;font:600 30px "JetBrains Mono",Menlo,monospace;border-radius:6px}}.mat.a span{{background:{BLUE};color:#fff}}
table{{border-collapse:collapse;width:100%}}th{{text-align:left;font-size:30px;color:{MUTED};font-weight:600;padding-bottom:16px}}
.wrong td{{width:50%;font-size:34px;line-height:1.3;padding:23px 26px 23px 50px;border-top:2px solid {GRID};vertical-align:top;position:relative}}.wrong td b{{position:absolute;left:0;font-size:36px}}.wrong td:last-child{{font-weight:600}}
.bugs{{display:flex;flex-direction:column;justify-content:space-between;flex:1;padding-bottom:20px}}.bug{{border-top:2px solid {GRID};padding-top:24px}}.bug h3{{font-size:40px;margin-bottom:10px}}.bug p{{font-size:33px;line-height:1.36;color:{MUTED}}}.bug .fix{{color:{INK};font-weight:600}}
.ba+.ba{{margin-top:64px}}.q{{font-size:34px;font-weight:600;line-height:1.2;margin-bottom:12px}}.sql{{padding:12px 26px;border-radius:14px;margin-bottom:10px}}.sql h4{{font-size:28px;margin-bottom:2px}}.sql code{{font-size:30px;line-height:1.32;display:block}}
.no{{background:#FCEEED}}.yes{{background:#EAF6EF}}mark{{background:#F5BDB9;color:inherit}}.why{{font-size:32px;color:{MUTED}}}
.legend{{display:flex;gap:44px;font-size:32px;font-weight:600;margin-bottom:20px}}.legend i{{display:inline-block;width:26px;height:26px;border-radius:6px;margin-right:14px;vertical-align:-3px}}.legend.sm{{font-size:30px;gap:34px;margin-top:18px}}
.ct{{font-size:32px;margin:12px 0 8px}}svg{{display:block;width:100%;flex:none;font-family:inherit}}.one{{font-size:32px;background:#EEF2FB;padding:12px 24px;border-radius:12px;margin-top:14px;align-self:flex-start}}
.score td{{font-size:38px;padding:20px 0;border-top:2px solid {GRID}}}.score td+td,.score th+th{{text-align:right;width:190px}}.score .exec td{{font-weight:700;font-size:46px}}
.cav{{font-size:28px;line-height:1.4;color:{MUTED};margin:14px 0 40px}}.bar{{display:flex;gap:4px;margin-top:10px}}.bar div{{height:72px;border-radius:6px;color:#fff;font-size:38px;font-weight:700;padding:10px 20px}}'''
html = "".join(s.replace("</section>", f'<div class="pg">{i}/{len(slides)}</div></section>') for i, s in enumerate(slides, 1))
(HERE / "carousel.html").write_text(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Learning LLM fine-tuning by hand, with Claude as my tutor</title><style>{CSS}</style><body>{html}</body></html>')
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={HERE/'carousel.pdf'}", (HERE/"carousel.html").as_uri()], check=True, capture_output=True, timeout=90)
print("wrote", HERE / "carousel.pdf")
