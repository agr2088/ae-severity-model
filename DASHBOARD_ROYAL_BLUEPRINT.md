# AE Severity Dashboard — "The Sovereign's Ledger" Blueprint

**Purpose of this document:** target design spec for a rebuilt `app.py`. Not code — a
blueprint to build against, the same way `AE_SEVERITY_BLUEPRINT.md` was a target
architecture, not a description of the repo as it stood. Implement section by section,
screenshot after each tab, critique against the "generic tell" checklist in §7 before
calling it done.

---

## 0. The concept, in one sentence

A pharmacovigilance case is a **petition brought before a court** — someone reports that a
medicine may have caused harm, and the system's job is to weigh the evidence and render a
verdict on how serious it is. That's not a metaphor bolted onto a generic dashboard —
it's what PV literally does, dressed in the vocabulary of a royal tribunal instead of a
SaaS admin panel. Every visual choice below comes from that one sentence.

Working title: **"The Sovereign's Ledger."** Three chambers instead of three tabs.

---

## 1. Design tokens

### Color — 6 named hex values, no cliché AI-default palette

| Token | Hex | Role |
|---|---|---|
| `--ink-throne` | `#150E24` | Page background — near-black violet, not flat black |
| `--royal-purple` | `#3B1E66` | Primary surfaces, panel fills, chamber walls |
| `--regal-gold` | `#D4AF37` | Signature accent — seals, verdicts, the crown gauge |
| `--parchment` | `#F1E7CE` | Text-on-dark, card surfaces in light contexts |
| `--crimson-seal` | `#8C1F3B` | Serious / SAE-positive signal, guardrail failures |
| `--verdigris` | `#4F7A72` | Non-serious / benign signal, passing guardrails |

This deliberately avoids the three current AI-design tells: no warm cream + terracotta,
no near-black + acid accent, no broadsheet hairline-rule newspaper layout. Purple-and-gold
on near-black ink is a genuine third path, and it's load-bearing for the court metaphor —
gold literally *is* how you mark something as authoritative in this palette.

### Typography — 3 roles, deliberately paired

| Role | Face | Use |
|---|---|---|
| Display | **Cormorant Garamond**, 600 weight | Chamber titles, the verdict headline, big numbers |
| Body | **Spectral** | Paragraph copy, tooltips, explanatory text |
| Data / utility | **IBM Plex Mono** | Hash values, sample counts, config table, log lines |

Cormorant + Spectral are both real serif families with historical weight (Cormorant is
modeled on 18th-century Garamond types) — appropriate for a "chronicle" without tipping
into a wedding-invitation cliché, because it's paired with a hard-edged mono face for
every number and hash. That contrast — ornamental display type next to ledger-flat mono
data — *is* the signature typographic move, and it recurs in every chamber.

Load both via Google Fonts in a single `st.markdown` block at the top of `app.py`:

```python
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700
&family=Spectral:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap"
rel="stylesheet">
""", unsafe_allow_html=True)
```

### Layout concept

Three chambers, each a distinct "room" the user walks into — not three interchangeable
tab panes with the same chrome. ASCII sketch:

```
┌────────────────────────────────────────────────────────┐
│  ⚜  THE SOVEREIGN'S LEDGER            [Train|Predict|Audit] │  ← gold hairline under active tab
├────────────────────────────────────────────────────────┤
│                                                            │
│   Chamber content — full-bleed royal-purple panel,        │
│   parchment-colored cards floating on it, gold seal        │
│   accents at load-bearing moments only (verdicts,          │
│   verified hash chain, winning ensemble weight)             │
│                                                            │
└────────────────────────────────────────────────────────┘
```

No sidebar. A sidebar is the templated-Streamlit-app tell; this app is small enough (3
chambers) that top tabs carry it, and it keeps the full width for the crown gauge and
Sankey census.

### Signature element

**The Wax Seal Verifier** — a literal wax-seal SVG on the Audit Trail chamber that is
gold and intact when `AuditLogger.verify()` passes, and cracks into two crimson halves
the instant a broken link is found. This is the one place the app spends its full
visual boldness. It directly visualizes the actual hash-chain integrity check from
Step 7 of the build — not decoration, the literal output of `verify()` rendered as the
thing a royal seal is *for*.

---

## 2. Chamber I — Train ("Convene the Court")

Functional purpose unchanged from the blueprint: show split stats before fetch, run the
pipeline, show val/test metrics and the val/test gap warning. Royal dressing:

**Pre-flight panel** (before "Fetch & Train" is pressed):
- Card titled "The Census" — shows expected train/val/test sample counts and positive
  rates as three stacked horizontal bars in `--verdigris` (train), `--regal-gold` (val),
  `--crimson-seal` (test), labeled in mono type. This *is* the guardrail preview the
  original blueprint asked for (§9) — just drawn as territory sizes instead of a bare
  table.

**Wow visualization #1 — The Census Sankey**
Once the split runs, replace the pre-flight bars with a Plotly Sankey diagram: raw
case pool flows into three streams (train / val / test), colored by the same three
tokens. Hovering a stream shows sample count + positive rate in a mono tooltip. This
is the single clearest way to make "no leakage between splits" *visible* rather than
asserted — the streams never merge back together, and that visual fact is the point.

```python
import plotly.graph_objects as go

fig = go.Figure(go.Sankey(
    node=dict(
        label=["Raw Cases", "Train", "Validation", "Test"],
        color=["#D4AF37", "#4F7A72", "#D4AF37", "#8C1F3B"],
        pad=24, thickness=18,
    ),
    link=dict(
        source=[0, 0, 0],
        target=[1, 2, 3],
        value=[n_train, n_val, n_test],
        color=["rgba(79,122,114,0.35)", "rgba(212,175,55,0.35)", "rgba(140,31,59,0.35)"],
    ),
))
fig.update_layout(paper_bgcolor="#150E24", font=dict(family="IBM Plex Mono", color="#F1E7CE"))
```

**Wow visualization #2 — The Privy Council Deliberation**
Renders the Step 5 ensemble weight sweep (`sweep_results`, RF weight 0.0–1.0 step 0.05)
as a line chart of F1 vs. RF weight, with a gold crown marker (Plotly custom marker
symbol or an SVG overlay) at the weight that wins. Copy: "The Council weighed 21
positions; the Crown ruled at RF = 0.65." This turns an otherwise-invisible internal
hyperparameter search into the one moment in the dashboard where the user watches a
decision get made, which is exactly what Step 5 was built to make legitimate.

**Metrics cards**: "Tuning Metrics (Validation)" and "Final Verdict (Test)" as two
parchment cards side by side, gold border on the test card only (test = the one that
counts). Val/test AUC gap >0.05 renders the test card's border in `--crimson-seal`
instead of gold, with copy: "The Council's read and the Crown's judgment disagree by
more than expected — treat this verdict cautiously." This is the leakage-symptom
warning from the original blueprint, given a face instead of a raw number.

---

## 3. Chamber II — Predict ("Bring the Petition")

Functional purpose: input a case, get an SAE probability. Royal dressing:

**Input form**: framed as "the petition" — age, sex, drug count, reaction count, PT,
country as form fields inside a single parchment card titled "The Petition." Plain,
active-voice labels throughout ("Patient age," not "age_years input") — the royal
framing lives in the chamber title and copy, not in disguising what each field is.

**Wow visualization #3 — The Crown Gauge**
Replace a generic progress bar / gauge chart with a custom SVG crown where the jewels
along the crown's band light up in sequence as SAE probability rises — 0–20% one gem
lit in `--verdigris`, rising through amber, to 80–100% all gems lit in `--crimson-seal`
with a subtle pulse. Built as inline SVG via `st.markdown(..., unsafe_allow_html=True)`
so gem fill-color is just a Python f-string swap based on the predicted probability —
no JS animation library needed, keeps it dependency-light.

Below the gauge: the verdict line in Cormorant Garamond, large — "**Serious, 78%
confidence**" or "**Not serious, 91% confidence**" — colored by the same
crimson/verdigris split. This is the actual headline number; the crown is the
attention-getter, the text is the thing a reviewer will actually screenshot into a
report, so it has to be legible and unambiguous on its own.

**Feature contribution strip** (if SHAP or feature importances are available from the
trained models): a horizontal strip of small "scrolls" — one per contributing feature,
ordered by magnitude, each showing feature name + direction arrow. Keep this
understated; it's supporting evidence, not a second signature element. If SHAP isn't
already wired into `predictor.py`, this is optional — don't add a new dependency just
for the visual; skip it before shipping a half-working explainability panel.

---

## 4. Chamber III — Audit Trail ("The Royal Chronicle")

Functional purpose: show the hash-chained JSONL log, let the user verify chain
integrity. Royal dressing:

**Wow visualization #4 — The Wax Seal Verifier** (the signature element, §1)
A prominent seal graphic at the top of the chamber. On chamber load, call
`AuditLogger.verify()` silently; render the intact gold seal if it passes. Add a
"Verify the Chronicle" button that re-runs it on demand — pressing it triggers a brief
wax-stamp animation (CSS `transform: scale` keyframe, 300ms, no external animation
library) before settling on the result. If verification fails, the seal cracks into two
halves that slide apart 6px, both rendered in `--crimson-seal`, with the specific
broken `entry_hash` named below it in mono type — findable, not just "something's
wrong."

**Wow visualization #5 — The Chain**
Below the seal, render the JSONL entries as a literal horizontal chain: small circular
links (`—○—○—○—`), each colored gold and connected by a thin line. Clicking a link
expands that entry's full JSON (event type, timestamp, hashes) in a mono-font
expander below. A broken-chain state (if verify fails) renders the link *after* the
break in crimson with a visibly gapped connector, so the exact point of tampering is
spatially obvious, not just logged as text. This is the direct visual encoding of the
Step 7 hash-chain design — the SHA-256(prev_hash + line) structure literally *is* a
chain, so drawing it as one isn't decorative, it's the accurate diagram.

**Log filter**: toggle between `runs_log.jsonl` (training runs) and
`ae_severity_log.jsonl` (operational/predict events), per the two-log split kept from
the original design. Plain toggle, no royal dressing needed here — it's a filter, not
a moment.

---

## 5. Global chrome

- **Header**: "⚜ THE SOVEREIGN'S LEDGER" in Cormorant Garamond 700, gold, with a small
  parchment-colored subtitle in Spectral italics: "AE Severity Tribunal." Tabs sit
  directly under it with a gold hairline under whichever is active — the only hairline
  in the whole design, reserved for navigation state so it stays meaningful.
- **Cold-start notice**: keep the existing ~60s cold-start warning from the original
  blueprint, styled as a small parchment banner, copy: "The court is convening — first
  load takes about a minute." Plain information, no metaphor overreach; a real wait
  deserves real information, not cleverness that obscures what's happening.
- **Empty states**: before any training run exists, the Train chamber's Census Sankey
  area shows a single line of Spectral italic copy — "No case has yet been heard" —
  rather than a blank chart or a spinner with nothing to spin for.
- **Responsive floor**: crown gauge and Sankey both need to degrade gracefully under
  ~500px width (stack vertically, shrink SVG viewBox) since Streamlit apps get viewed
  on laptops in split-screen often. Test at narrow width before shipping.

---

## 6. Implementation notes

- **Libraries**: `streamlit`, `plotly` (Sankey + weight-sweep line chart — already a
  reasonable add, avoid pulling in a second charting library for the SVG pieces).
  Crown gauge, wax seal, and chain are hand-built inline SVG/CSS via
  `st.markdown(unsafe_allow_html=True)` — no JS animation library, keeps the
  dependency surface unchanged from the current `requirements.txt` plus `plotly`.
- **File layout**: keep dressing separate from logic. New `dashboard/theme.py` holding
  the CSS/font injection block and small SVG-builder functions
  (`crown_gauge_svg(probability)`, `wax_seal_svg(verified: bool)`,
  `chain_svg(entries, broken_at=None)`), imported into `app.py`. Keeps `app.py`
  readable and keeps the pipeline-calling logic untouched by the redesign.
- **Don't reskin the guardrail exceptions.** `MIN_TRAIN_SAMPLES` / `MIN_POSITIVE_RATE`
  failures should still surface as a plain, clearly-worded error — not a "the Crown
  rejects this petition" flourish that makes an actionable error harder to parse at a
  glance. Save the royal voice for framing, not for error text a user needs to act on
  under time pressure.
- **Test after each chamber**, same discipline as the original build: implement
  Chamber I, run the app, screenshot, critique against §7 below, then move to Chamber
  II. Don't build all three chambers before looking at any of them.

---

## 7. Self-critique checklist before calling it done

Run this against the built dashboard, not just this document:

1. [ ] Would this design be mistaken for a generic Streamlit template with a purple
   CSS override? If yes, the Sankey/crown/seal/chain aren't distinctive enough yet —
   they're the whole point, not garnish.
2. [ ] Does every gold accent mark something actually load-bearing (a verdict, a
   verified chain, a winning weight), or has gold crept in as generic decoration? Cut
   any instance of the latter.
3. [ ] Is the verdict text in Chamber II legible and unambiguous with the crown SVG
   removed entirely? If not, the visualization is carrying information the text
   should carry on its own.
4. [ ] Does the chain visualization in Chamber III show the *actual* verify() result,
   or a fake/randomized state? It must be wired to the real hash check — this is
   read as trustworthy specifically because it isn't decorative.
5. [ ] Sidebar-free, hairline reserved for tab state only, no cream+terracotta or
   near-black+neon default bleeding in anywhere.
6. [ ] Keyboard focus visible on the tab switcher and the "Verify the Chronicle"
   button; reduced-motion users get the seal/chain state changes without the
   animation (instant swap, respecting `prefers-reduced-motion`).

---

*This is a target-state design spec, not a description of any current `app.py`. Build
against it chamber by chamber, screenshotting and checking against §7 as you go —
same discipline as the pipeline audit that got the rest of this repo to 18/18 passing.*
