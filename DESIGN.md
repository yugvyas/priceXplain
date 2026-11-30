---
name: PriceXplain
description: Fair-price survey of residential listings, drawn as a sanctioned building plan on blueline paper.
colors:
  line-ink: "#24358A"
  ink-soft: "#5A6BA8"
  focus-violet: "#5B3E96"
  below-green: "#1E7A4E"
  verify-red: "#B3261E"
  blueline-paper: "#F3F6F8"
  paper-raised: "#FAFBFC"
  drafting-well: "#E6ECF2"
  drawing-black: "#14181F"
  secondary-text: "#3F4A5C"
  rule: "#C3CFDC"
  grid-line: "#DCE4EC"
typography:
  display:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 780
    lineHeight: 1.05
    letterSpacing: "-0.02em"
    fontVariation: "\"wdth\" 118"
  stamp-figure:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 720
    lineHeight: 1.15
    letterSpacing: "0.01em"
    fontVariation: "\"wdth\" 85"
    fontFeature: "\"tnum\""
  headline:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 680
    lineHeight: 1.25
  title:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 620
    lineHeight: 1.35
    fontVariation: "\"wdth\" 90"
  body:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.5
  body-sm:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.45
  figure:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 640
    lineHeight: 1.25
    fontFeature: "\"tnum\""
  label:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.6875rem"
    fontWeight: 640
    lineHeight: 1.2
    letterSpacing: "0.08em"
    fontVariation: "\"wdth\" 75"
  label-field:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 640
    lineHeight: 1.2
    letterSpacing: "0.07em"
    fontVariation: "\"wdth\" 75"
rounded:
  drafting: "2px"
  stamp: "3px"
  pin: "50%"
spacing:
  xs: "0.35rem"
  sm: "0.5rem"
  md: "0.75rem"
  lg: "1.25rem"
  xl: "2.25rem"
  grid: "24px"
components:
  title-block:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.drawing-black}"
    rounded: "0"
    padding: "0.55rem 0.8rem"
  sheet-tab:
    backgroundColor: "transparent"
    textColor: "{colors.secondary-text}"
    typography: "{typography.title}"
    padding: "0.55rem 1.1rem"
  sheet-tab-hover:
    backgroundColor: "{colors.drafting-well}"
    textColor: "{colors.line-ink}"
  sheet-tab-active:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.line-ink}"
  input-well:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.drawing-black}"
    rounded: "{rounded.drafting}"
  button-secondary:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.line-ink}"
    rounded: "{rounded.drafting}"
  button-secondary-hover:
    backgroundColor: "{colors.drafting-well}"
    textColor: "{colors.line-ink}"
  stamp-focus:
    backgroundColor: "rgba(255,255,255,0.35)"
    textColor: "{colors.focus-violet}"
    typography: "{typography.stamp-figure}"
    rounded: "{rounded.stamp}"
    padding: "0.35rem 0.7rem 0.3rem"
  stamp-below:
    textColor: "{colors.below-green}"
    rounded: "{rounded.stamp}"
  stamp-verify:
    textColor: "{colors.verify-red}"
    rounded: "{rounded.stamp}"
  stamp-ink:
    textColor: "{colors.line-ink}"
    rounded: "{rounded.stamp}"
  statement-table:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.drawing-black}"
    typography: "{typography.figure}"
    padding: "0.5rem 0.75rem"
  statement-head:
    backgroundColor: "{colors.drafting-well}"
    textColor: "{colors.secondary-text}"
    typography: "{typography.label}"
  dimension-string:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.drawing-black}"
    padding: "0.75rem 0.9rem 0.6rem"
  plan-key:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.secondary-text}"
    typography: "{typography.body-sm}"
    padding: "0.45rem 0.7rem"
  empty-state:
    backgroundColor: "rgba(250,251,252,0.6)"
    textColor: "{colors.secondary-text}"
    padding: "1.5rem"
---

# Design System: PriceXplain

## Overview

**Creative North Star: "The Sanctioned Plan"**

Every listing is drawn the way an Indian municipal authority sanctions a building plan, printed as an ammonia blueline: cool paper on a fine drafting grid, blue-violet line ink, a title block for the masthead, ruled statements for figures, rubber stamps for verdicts. The fair price is a dimension, and its reasons are the dimension string that adds up to it. The system exists to refuse the KPI-cards-plus-tabs real-estate dashboard; nothing here is a card, a tile or a gauge. Everything is a drawing part that carries data.

Density is that of a working drawing: compact, ruled, legible at a glance, with tabular figures locked in right-aligned columns. The stack is Streamlit, so the world is applied in two layers: the native widgets (tabs, selects, sliders, segmented controls, pills, number inputs, the dataframe) are themed through `.streamlit/config.toml` plus `app/assets/style.css`, and the drawing parts (title block, sheet heads, stamps, statements, dimension strings, plan key) are custom HTML injected with `st.markdown`. The site plan is drawn in Plotly on longitude and latitude directly over the paper, with no web map tiles.

Colour is semantic, not decorative. Line ink draws structure. Three data inks carry meaning: green for below fair value, red pencil for verify, and violet only for whatever is in focus. Amber was deliberately removed from the palette; there is no fourth state colour.

**Key Characteristics:**
- Blueline paper (cool off-white) under a 24px drafting grid, visible behind every sheet.
- Structure drawn in line ink: 1.5px frames around sheet-level drawings, 1px rules inside them.
- One variable face, Archivo; the width axis does the role work (condensed labels, wide wordmark).
- Tabular figures everywhere a number lives; Indian digit grouping (₹1,00,00,000) and lakh/crore short forms (₹38.6L, ₹1.00 Cr).
- Rubber stamps that always carry a figure, rotated −2° and landing with a short press.
- 45° tick-ended dimension lines for explanations, ranges, benchmarks and the scale bar.
- Flat: no shadows anywhere.

## Colors

A cool blueline print: near-neutral blue-grey paper, one blue-violet line ink with a softer tint, and three reserved data inks.

### Primary
- **Diazo Line Ink** (`line-ink`): the drawing itself. Title-block and sheet frames, the active sheet tab, the sheet-tab baseline, the Area Statement border, dimension segments that raise the price, plot-number pins, the scale bar, the north arrow, the city-centre crosshair, links, the secondary button outline, the caret, and the "ink" (neutral) stamp. Also Streamlit's `primaryColor`, so native slider, selected segment and focus states draw in it.
- **Soft Line Ink** (`ink-soft`): the lighter stroke for things that lower the price (dashed down-segments) and for locality names lettered on the site plan.

### Secondary
- **Sanction Violet** (`focus-violet`): the thing in focus, and nothing else. The selected plot on the site plan (paper knockout, 16%-tint ring, solid dot, boxed plot label), the fair-value total row and its pin in a dimension string, the range dimension on Valuation, the emphasised row of a statement table, the "Fair asking price" stamp, "Your property" in the benchmark dimensions, and the keyboard focus ring (2px outline, 2px offset).

### Tertiary
- **Approved Green** (`below-green`): below fair value. Deal dots on the site plan (62% opacity, size scaled 6 to 13px by gap), the "Below" column figures in the Area Statement, the "Below fair value" stamp, the listed-price gap row and segment, a "good" yield stamp.
- **Red Pencil** (`verify-red`): verify. Open circles for gaps of 50% or more (likely data errors), the "Below" figure for those rows, the "Verify" stamp, a listed price above fair value, a "below average" yield stamp.

### Neutral
- **Blueline Paper** (`blueline-paper`): the app background beneath the grid; Streamlit `backgroundColor`.
- **Raised Paper** (`paper-raised`): the surface of every drawn sheet: title block, active tab, inputs, statements, dimension strings, plan key, expander, site-plan sheet fill (at 55%), hover labels. Also the paper knockout behind the focused plot.
- **Drafting Well** (`drafting-well`): statement header band, tab and secondary-button hover, Streamlit `secondaryBackgroundColor`.
- **Drawing Black** (`drawing-black`): primary text and running totals.
- **Secondary Text** (`secondary-text`): asides, ledes, hints, labels, captions, negative effects; holds at least 4.5:1 on paper.
- **Rule** (`rule`): 1px internal dividers, plan-key and expander borders, muted benchmark segments, scrollbar thumb, dashed empty-state border.
- **Grid Line** (`grid-line`): the 24px drafting grid and the dashed separators between dimension rows.

### Named Rules
**The Reserved Violet Rule.** Violet marks what is in focus: one selected plot, one fair value, one emphasised row, your property. It is never a category colour, a hover colour or decoration. If two unrelated things on a screen are violet, one of them is wrong.

**The Three States Rule.** Data colour has exactly three meanings: green (below fair value), red pencil (verify, or above fair value), and ink (neutral/average). No amber, no traffic-light gradient; a middling result is drawn in ink.

**The Ink Draws Structure Rule.** Sheet-level drawings are framed in line ink at 1.5px; everything inside them is divided with the 1px rule colour. Fills stay paper; the only pattern is the drafting grid.

## Typography

**Display Font:** Archivo (variable, wdth 62–125, wght 300–800, loaded from Google Fonts), falling back to system-ui, sans-serif
**Body Font:** Archivo (same family)
**Label Font:** Archivo at condensed width (`"wdth" 75`)

**Character:** One engineered grotesque doing every job, the way a drawing office letters a plan with one hand. Width carries the hierarchy: wide and heavy for the wordmark, condensed and tracked uppercase for drawing labels, narrower for stamp figures and tabs.

### Hierarchy
- **Display** (780, 1.6rem, line-height 1.05, −0.02em, wdth 118): the PriceXplain wordmark in the title block, in line ink. Used once.
- **Stamp Figure** (720, 1.6rem, wdth 85, tabular): the big number inside a stamp (49%, ₹56.0L, 2.75%).
- **Headline** (680, 1.125rem): sheet heads ("Site plan — Bangalore", "Area statement", "Why this price", the selected plot's heading).
- **Title** (620, 0.9375rem, wdth 90): sheet tabs. Title-block values use the same size at 560.
- **Body** (400, 0.9375rem, line-height 1.5): ledes, capped at 70ch. Base size is 15px (`baseFontSize = 15`).
- **Body Small** (400, 0.8125rem, line-height 1.45): dimension notes (75ch cap), sheet-head asides, plan-key text, field echoes, footer.
- **Figure** (640, 0.875rem, tabular): statement values, effect and running columns in dimension strings.
- **Label** (640, 0.6875rem, 0.08em, uppercase, wdth 75): title-block field labels, statement and dimension-string column heads, the plan key's "KEY", the small line of a stamp.
- **Label Field** (640, 0.75rem, 0.07em, uppercase, wdth 75): every Streamlit widget label.

### Named Rules
**The One Face Rule.** Archivo only. Change width or weight to change role; never add a second family.

**The Locked Figures Rule.** Every number renders with tabular figures and sits right-aligned in its column, so a running total reads down a straight edge. Rupee figures use Indian grouping for full values and L/Cr short forms elsewhere. Negative figures use the true minus sign (−, U+2212), never a hyphen; positive effects carry an explicit +.

## Layout

The page is a sheet set on a drafting table: blueline paper with a 24px grid (1px lines in `grid-line`, offset −1px), a centred container capped at 1360px, 1.25rem top padding. Streamlit's header decoration and sidebar controls are hidden; the sidebar is collapsed.

**Sheet order.** A five-cell title block masthead (wordmark cell 1.4fr, then Cities, Listings surveyed, Model accuracy, Data) sits over three sheet tabs: Deal Finder, Valuation, Rental Yield. A ruled footer title strip closes every sheet (1.5px ink top rule, 2.5rem above).

**Deal Finder.** Lede, then controls inline in three columns (City segmented control, threshold slider, bedroom pills) with budget and data-quality filters folded into an expander. Below: site plan at 7/12 beside the Area Statement at 5/12. The selected plot's detail opens beneath at 4/12 (stamp + statement) and 8/12 (dimension string), with its sheet head 2.25rem clear of the plan.

**Valuation and Rental Yield.** Inputs at 5/12 left, the drawn result at 7/12 right. Each column opens with a sheet head (headline over a 1px rule, aside right-aligned on the baseline).

**Spacing rhythm.** 0.35rem for icon and key gaps, 0.5rem/0.75rem for cell padding, 0.75rem under sheet heads, 1.25rem between major bands, 2.25rem before a detail sheet.

**Responsive.**
- At 900px and below, the title block folds to two columns with the wordmark spanning the top.
- At 640px and below, Streamlit columns stack; the City control scrolls in one row rather than orphaning a city; the site plan is cropped to its 4:3 sheet (`max-height: calc(75vw − 8px)`); dimension strings drop their tracks and keep factor, effect and running total in three columns. The Area Statement leads with Locality (truncated to 16 characters with an ellipsis) so that Locality, Below, Listed and Fair fit a 390px screen; Plot (and City, in the all-cities view) follow behind a horizontal scroll, since plot numbers also label the map pins and the selected plot's heading.

## Elevation & Depth

None. The system is a flat print: no `box-shadow` anywhere. Depth is conveyed by paper over paper (raised sheets on the gridded table) and by line weight: 3px for a total dimension, 2.5px for the benchmark city, 2px for stamp borders, 1.5px for sheet frames and dimension segments, 1px for internal rules, dashed 1px between dimension rows.

### Named Rules
**The Flat Print Rule.** A blueline has no shadows. If something needs to stand forward, give it a heavier ink line or put it on raised paper.

## Shapes

Drafting corners: square to 2px (`baseRadius` and `buttonRadius`, the expander) on every container and control; the title block, statements and dimension strings are square. The stamp is the one softened rectangle (3px) and the one rotated object (−2°). Circles are reserved for marks: site-plan dots, dimension pins (9px), the focus ring, and Streamlit's round bedroom pills. Dimension lines end in 45° ticks (1.5px × 11px, rotated 45°); downward effects draw dashed. Plot numbers are boxed (P-00000) like drawing references, and a north arrow (outlined kite, half filled) marks orientation.

## Components

### Title Block (masthead)
A drawing's title block: 1.5px line-ink frame on raised paper, five cells divided by 1px rules, each a condensed uppercase label over a value. The first cell carries the wordmark and the subtitle "Fair-price survey of residential listings". Carries real figures only (cities, listings count, typical error, data source link).

### Navigation (sheet tabs)
Streamlit tabs restyled as drawing-sheet tabs: a 1.5px ink baseline, tabs at title size and wdth 90 in secondary text. Hover fills with the drafting well and turns ink. The active tab is boxed in 1.5px ink on raised paper with its bottom edge knocked out into the sheet. Streamlit's highlight bar is hidden. Each tab carries a Streamlit Material icon (location pin, ruler, payments). Transitions are 160ms on `cubic-bezier(0.16, 1, 0.3, 1)`.

### Sheet Head
Headline left, aside right on a shared baseline, over a 1px rule. Asides use body-small with bold figures in drawing black. Optional north mark.

### Inputs / Fields
Streamlit widgets drawn as drafting wells: raised-paper fill, visible 1px rule border (`showWidgetBorder`), 2px corners, uppercase condensed labels. Focus is a 2px violet outline offset 2px. Number inputs echo their value beneath in Indian grouping and short form (₹1,00,00,000 · ₹1.00 Cr). Selected segments and the slider take line ink from the theme.

### Buttons
- **Shape:** drafting corner (2px).
- **Secondary (the only custom variant in use):** raised paper, line-ink text and border, weight 640. Hover fills with the drafting well. 160ms colour transitions.

### Stamp (signature)
A rubber stamp that always carries a figure: 2px border in its own ink, 3px corners, rotated −2°, a faint white wash, a condensed uppercase small line over a big tabular figure. Four inks: focus (fair asking price), below (below fair value), verify (likely data error), ink (average yield). It lands with a 220ms scale-from-1.06 press, disabled under reduced motion.

### Statement Table
A ruled schedule: 1.5px ink frame on raised paper, a drafting-well header band with condensed uppercase labels, 1px rule between rows, label left with an optional small hint beneath, value right in bold tabular figures. One row may be emphasised in violet (fair value, net yield, estimate per sq ft).

### Dimension String (signature)
The explanation. A framed chain on a shared log-price axis: it starts at "Typical listing" (an open pin), applies each of seven grouped factors (Locality price level, Floor area, Bedrooms, Position in city, City, Amenities, Listing type) in order of size, and closes exactly on the fair value. Each row shows the factor with its detail, a tick-ended segment (solid ink for up, dashed soft ink for down), the effect as a percentage of price (SHAP on log price, one decimal under 1%), and the running total. The total row is violet with a 3px segment and filled pin; an optional gap row draws listed price in green (or red pencil when above). Below 640px the tracks drop. A sentence beneath names the two largest factors.

### Range Dimension and Benchmark Dimensions
The same dimension grammar reused: Valuation's ±15% band is a violet tick-ended line with a centre mark and low/mid/high figures. Rental Yield's benchmarks are tick-ended bars on a shared scale, muted in rule colour, the chosen city in 2.5px ink, your property in violet.

### Site Plan (signature)
Drawn in Plotly over the paper, no tiles. A 1.5px ink frame on a 55% raised-paper fill, kept to about 4:3 with true aspect. Each sheet carries a title (city, plot count, verify count), a CENTRE crosshair, a scale bar drawn as a tick-ended dimension, a north arrow, up to four uppercase locality names in soft ink and up to four boxed plot-number pins with leader lines, all placed to avoid overprinting. Listings record only a locality, so plots are spread in a deterministic ring of at most 0.7 km around the locality's geocoded centre (a dot-density convention), disclosed in the plan key. "All cities" draws four small sheets in a 2 × 2 grid instead of one zoomed-out map.

### Plan Key
A boxed drawing key under the site plan: rule border on raised paper, "KEY" in condensed ink caps, swatches for below fair value, verify, selected plot and plot-number pin, and a full-width source line disclosing the ring spread and OpenStreetMap credit.

### Area Statement
The ranked schedule, a Streamlit dataframe framed in 1.5px ink on raised paper with fixed-width columns (Locality, Below, Listed ₹, Fair ₹, Plot, plus City in the all-cities view). Gap figures are floored and coloured green or red pencil at weight 650. Single-row selection drives the focused plot and the detail sheet.

### Empty State
A dashed 1.5px rule box with secondary text and the remedy in bold ink.

## Do's and Don'ts

### Do:
- **Do** keep violet for the single thing in focus: the selected plot, the fair value, the emphasised statement row, your property, the keyboard focus ring.
- **Do** express every explanation as a dimension that closes on its total: tick-ended segments, a running column, an exact closing figure.
- **Do** frame sheet-level drawings in 1.5px line ink on raised paper, and divide their insides with 1px rule lines.
- **Do** set every number in tabular figures, right-aligned, with Indian grouping or L/Cr short forms.
- **Do** make stamps carry a figure and a verdict, in one of the four stamp inks.
- **Do** draw maps as plans on the paper (frame, scale bar, north arrow, centre mark) and disclose any positional approximation in the key.
- **Do** honour `prefers-reduced-motion`: no stamp press, no transitions.

### Don't:
- **Don't** build KPI cards, metric tiles or a cards-plus-tabs dashboard; figures live in title blocks, statements and stamps.
- **Don't** use violet as a category, hover or brand colour.
- **Don't** add amber or any fourth state colour; middling results are drawn in ink.
- **Don't** use shadows, gradients or rounded cards; the only pattern is the 24px drafting grid.
- **Don't** add a second typeface; change Archivo's width or weight instead.
- **Don't** use web map tiles under the site plan.
- **Don't** place a stamp that carries no data.
