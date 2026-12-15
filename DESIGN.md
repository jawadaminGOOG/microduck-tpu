---
name: Microduck Live
description: Daylight industrial-design model studio console for real-time 3D robotics control and safety telemetry.
colors:
  signal-orange-btn: "#c84b0e"
  signal-orange-btn-hover: "#b24009"
  signal-orange: "#e85d1a"
  signal-orange-tint: "#fef1ea"
  signal-orange-border: "#f4c8b0"
  safety-crimson: "#c92a2a"
  safety-crimson-hover: "#ad2121"
  safety-crimson-tint: "#fdf0f0"
  safety-crimson-border: "#f3c4c4"
  tof-slate: "#263547"
  caution-amber: "#9c4a00"
  caution-tint: "#fef3c7"
  terracotta-obstacle: "#db573b"
  rail-slate: "#273444"
  rail-slate-active: "#364659"
  rail-ink: "#cbd5e1"
  surface: "#ffffff"
  surface-subtle: "#f4f6f8"
  stage-stone: "#e3e6e8"
  hairline: "#d8dee4"
  hairline-strong: "#c5ced7"
  ink-primary: "#141c26"
  ink-secondary: "#4a5562"
  ink-muted: "#5c6773"
typography:
  headline:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "21px"
    fontWeight: 700
    lineHeight: 1.4
    letterSpacing: "-0.015em"
  title:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "16.5px"
    fontWeight: 700
    lineHeight: 1.4
    letterSpacing: "normal"
  section-title:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "13.5px"
    fontWeight: 700
    lineHeight: 1.4
    letterSpacing: "normal"
  body:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "normal"
  label:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.4
    letterSpacing: "normal"
  caption:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "normal"
  micro:
    fontFamily: "'Cabin', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "11px"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "normal"
rounded:
  xs: "4px"
  sm: "6px"
  md: "8px"
  lg: "12px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "18px"
components:
  button-primary:
    backgroundColor: "{colors.signal-orange-btn}"
    textColor: "{colors.surface}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "38px"
  button-primary-hover:
    backgroundColor: "{colors.signal-orange-btn-hover}"
    textColor: "{colors.surface}"
  button-estop:
    backgroundColor: "{colors.safety-crimson}"
    textColor: "{colors.surface}"
    typography: "{typography.section-title}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "36px"
  button-estop-hover:
    backgroundColor: "{colors.safety-crimson-hover}"
    textColor: "{colors.surface}"
  button-outline:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.section-title}"
    rounded: "{rounded.md}"
    padding: "0 14px"
    height: "36px"
  button-quick:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "0 10px"
    height: "32px"
  segmented-item-active:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "5px 11px"
  input-command:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.section-title}"
    rounded: "{rounded.md}"
    padding: "0 12px"
    height: "38px"
  chip-skill:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "2px 9px"
  chip-skill-active:
    backgroundColor: "{colors.signal-orange-tint}"
    textColor: "{colors.signal-orange-btn}"
    rounded: "{rounded.pill}"
    padding: "2px 9px"
  pill-rec-live:
    backgroundColor: "{colors.safety-crimson-tint}"
    textColor: "{colors.safety-crimson}"
    typography: "{typography.caption}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
  pill-status:
    backgroundColor: "{colors.surface-subtle}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "4px 10px"
  card-skill:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "9px 10px"
  rail-nav-item-active:
    backgroundColor: "{colors.rail-slate-active}"
    textColor: "{colors.surface}"
    typography: "{typography.micro}"
    padding: "6px 4px"
    width: "56px"
  tof-readout:
    backgroundColor: "{colors.tof-slate}"
    textColor: "{colors.surface}"
    rounded: "{rounded.md}"
    padding: "6px"
---

# Design System: Microduck Live

## Overview

**Creative North Star: "The Daylight Model Studio"**

Microduck Live treats robotics telemetry like a bright industrial-design bench rather than a dark sci-fi cockpit. The live 3D robot sits on a luminous mineral-stone cyclorama framed by a deep slate-blue navigation rail and crisp white instrument chrome. Every panel, border, and numeric readout exists to make robot posture, active voice backend, and safety envelope unmistakably legible at a glance during live demos and policy testing.

Color carries strict operational meaning. Neutrals stay quiet so two calibrated signal hues—burnished signal orange for voice interaction and slow-zone cues, and safety crimson for E-STOP, live recording, and hard-stop limits—register immediately without competing for attention. The system explicitly rejects dark neon-grid dashboards, frosted-glass floating clutter, and decorative animation.

**Key Characteristics:**
- **Stage-first framing:** A seamless light cyclorama dominates the viewport (~72% width on desktop) while chrome stays pinned to slim outer edges.
- **High-contrast daylight chrome:** Pure white top bar and right telemetry drawer divided by 1 px cool-stone hairlines, anchored by a single deep slate-blue left rail.
- **Safety-coded color grammar:** Signal orange marks interactive voice controls and the 450 mm SLOW envelope; safety crimson is reserved strictly for E-STOP, active REC state, faults/blocks, and the 220 mm STOP envelope.
- **Tabular instrument typography:** A single humanist sans family (`Cabin`) handles UI labels and live readouts with `tabular-nums` alignment so streaming values never jitter.
- **Honest labeling:** Simulation-only preview skills, deterministic local intent vs. cloud Gemini routing, and fail-closed REC faults carry explicit, non-dismissible visual cues.

## Colors

A daylight-neutral palette of pure white chrome and cool stone grays keeps the stage luminous, reserving deep slate for structural anchors and two strict signal hues for action and safety.

### Primary
- **Signal Orange Dark** (`signal-orange-btn`): Primary voice CTA fill (`Push to Talk`), active camera preset and active skill label text, keyboard focus ring (`2px solid`), warning status text, SLOW metadata label, and text input caret. Darkened specifically to preserve ≥4.5:1 contrast for white button text and tinted-pill labels.
- **Signal Orange Hover** (`signal-orange-btn-hover`): Hover fill for the primary `Push to Talk` button.
- **Signal Orange** (`signal-orange`): Active switch tracks (`Hey duck`, `Obstacle`, settings switches), active slider progress bar and thumb border, active skill chip outline, brand mark beak/feet, and the 3D 450 mm SLOW floor arc.
- **Signal Orange Tint** (`signal-orange-tint`): Soft warm fill behind the `Hey duck` wake pill, active camera preset, active skill chip, and warning status pill (REC LED fault).
- **Signal Orange Hairline** (`signal-orange-border`): 1 px border framing tinted orange pills (`Hey duck` and warning status).

### Secondary
- **Safety Crimson** (`safety-crimson`): Latching `E-STOP` button fill, active `REC` pill text and pulsing dot, active listening `Push to Talk` fill, `STOP` zone indicator, danger status text, stage alert copy, blocked audit entries, and the 3D 220 mm STOP floor arc.
- **Safety Crimson Hover** (`safety-crimson-hover`): Hover fill for the `E-STOP` button.
- **Safety Crimson Tint** (`safety-crimson-tint`): Fill for the live `REC` pill and danger status pill (`E-STOP` or fallen posture).
- **Safety Crimson Hairline** (`safety-crimson-border`): 1 px border for live `REC` pills, danger status pills, and floating stage alert banners.

### Tertiary
- **ToF Slate** (`tof-slate`): Deep slate instrument canvas for the crisp 8×8 VL53L5CX depth matrix (`border: 1px solid #1e2a38`, internal cell gridlines `rgba(186, 206, 228, 0.16)`), providing contrast for white-to-ice-blue proximity cells.
- **Caution Amber** (`caution-amber`): Text and warning accents for fail-closed REC LED faults (`#fff5e6` fill, `#f3c88b` border, `#c85c00` dot) and warning-level audit events.
- **Caution Tint** (`caution-tint`): Pale amber fill paired with `#92400e` text and `#f5d08a` border for `UNAPPROVED · SIM ONLY` preview skill badges.
- **Terracotta Obstacle** (`terracotta-obstacle`): Matte 3D material color for the movable obstacle block in the WebGL2 stage so it separates cleanly from the cool stone cyclorama and white-and-orange robot.

### Neutral
- **Rail Slate** (`rail-slate`): Background of the slim left navigation rail (and sticky bottom bar on mobile).
- **Rail Slate Active** (`rail-slate-active`): Highlight fill behind the currently selected rail navigation tab, paired with white label text and a warm orange-tinted active icon (`#f38850`).
- **Rail Ink** (`rail-ink`): Default muted icon and label color on the dark navigation rail.
- **Studio White** (`surface`): Primary background for the top bar, docked right drawer, floating stage cards, active segmented buttons, inputs, and default outline buttons.
- **Subtle Surface** (`surface-subtle`): Recessed fill for segmented control tracks, idle `REC` and status pills, and hover states on outline buttons and chips.
- **Stage Stone** (`stage-stone`): Document canvas fallback matching the mineral-stone studio backdrop; the live 3D viewport layers a radial studio key glow over a soft linear cyclorama (`linear-gradient(155deg, #dddfe5 0%, #c8d0d7 38%, #dfe3e7 72%, #eef1f4 100%)`).
- **Cool Hairline** (`hairline`): 1 px structural divider separating the top bar, right drawer, floating stage bars, and skill cards.
- **Strong Hairline** (`hairline-strong`): 1 px interactive border for text inputs, outline buttons, quick-command chips, skill chips, and 3D distance tags.
- **Primary Ink** (`ink-primary`): Headings, active control labels, primary telemetry values, and dark text on white surfaces.
- **Secondary Ink** (`ink-secondary`): Inactive segmented buttons, camera presets, motion table labels, audit entries, and descriptive panel notes.
- **Muted Ink** (`ink-muted`): Drawer subtitle, input placeholders, quiet metadata labels, and the last-command caption.

### Named Rules
**The Two-Signal Rule.** Signal orange (`signal-orange-btn` / `signal-orange`) belongs exclusively to interactive voice controls, active selection highlights, and the 450 mm SLOW envelope. Safety crimson (`safety-crimson`) belongs exclusively to E-STOP, live recording/listening, hard-stop limits, and fault/block states. Never introduce decorative accent colors.

**The Contrast-First Orange Rule.** Use `signal-orange` (`#e85d1a`) for fills without text (switch tracks, slider fills, strokes, 3D floor arcs) and `signal-orange-btn` (`#c84b0e`) whenever orange carries text or acts as a text color on light surfaces.

## Typography

**UI & Display Font:** `Cabin` (bundled variable WOFF2, weights 400–700, fallback `-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`)
**Numeric Treatment:** `Cabin` with `font-variant-numeric: tabular-nums` (no separate monospace family)

**Character:** `Cabin` brings clean, humanist warmth that pairs naturally with physical industrial-design tools without the stiffness of geometric tech fonts. Tight weight jumps (500–700) and tabular numerals keep dense telemetry tables calm and scannable.

### Hierarchy
- **Headline** (`headline` — 700, 21 px desktop / 18 px mobile, 1.4 line-height, -0.015 em): Application wordmark (`Microduck Live`) in the top bar.
- **Title** (`title` — 700, 16.5 px, 1.4 line-height): Right drawer panel header (`Telemetry & Control`, `Skills Bank`, `Safety Supervisor`, `Audit Log`, `Console Settings`).
- **Section Title** (`section-title` — 700, 13.5 px, 1.4 line-height): Right drawer section headings (`8×8 ToF`, `Obstacle`, `Motion`, `Skills`, `Audit`) and skill card names; weight 600 at 13.5 px is shared by top-bar action buttons and command inputs.
- **Body** (`body` — 400, 14 px, 1.4 line-height): Document base size, session timer (500, tabular), and primary `Push to Talk` CTA (700).
- **Label** (`label` — 600, 13 px, 1.4 line-height): Segmented toggles, camera preset buttons, status pills, wake toggle, quick-action buttons, motion telemetry rows, and obstacle distance value.
- **Caption** (`caption` — 400, 12.5 px, 1.35–1.45 line-height): Drawer subtitle, audit feed items, panel explanatory notes, last-command caption, and `REC` pill label (700, +0.03 em).
- **Micro** (`micro` — 500, 11 px, 1.2 line-height): Left navigation rail tab labels beneath 20 px icons.

### Named Rules
**The Tabular Instrument Rule.** Every live numeric readout—session timer, Hz/posture status pill, obstacle distance, 3D clearance callout, ToF badge, and motion telemetry (`vx`, `ωz`, `Tilt`, `MG peak`)—must set `font-variant-numeric: tabular-nums` so streaming 50 Hz updates never shift column edges.

**The Single-Family Discipline.** Do not load a second display or monospace typeface; establish hierarchy through weight (400 / 600 / 700), size steps (11 px to 21 px), and ink contrast (`ink-primary` vs. `ink-secondary` vs. `ink-muted`).

## Layout

Microduck Live uses a locked, full-viewport (`100vw × 100vh`) three-zone CSS Grid shell on desktop (`> 960px`) with zero page scroll:

- **Left Rail:** Fixed `71px` column spanning full viewport height (`rail`), centered flex column with `12px 6px 14px` padding and `6px` vertical nav gap.
- **Top Bar:** Fixed `64px` row spanning stage and drawer (`topbar`), 3-column grid (`auto 1fr auto`), `0 18px` padding and `16px` gap so brand + backend sit left, live REC/timer/status center cleanly, and `Reset` + `E-STOP` anchor top-right.
- **Central 3D Stage:** Flexible `minmax(0, 1fr)` center (`stage`) hosting the full-bleed WebGL2 canvas (or server MJPEG fallback). Floating overlays inset `16px` from stage edges (`camera-presets` top-left, `stage-alert` top-right, `voice-bar` `14px` from bottom and `16px` left/right).
- **Docked Right Drawer:** Fixed `264px` column (`drawer`) with `12px 15px 14px` padding, `8px` vertical rhythm, `9px` inter-section panel gap, and thin internal scroll only when a secondary panel overflows.

**Responsive Breakpoint (`<= 960px`):** The shell unlocks document scroll (`overflow: auto`) and collapses to a single-column vertical stack: `topbar` (compact 2-row header hiding session timer and divider) → `stage` (`310px` canvas height with the voice bar unpinned to static flow below with wrapping controls) → `drawer` (full-width stacked panels with `72px` bottom clearance) → `rail` (horizontal `position: sticky; bottom: 0` navigation bar hiding the brand mark).

**Spacing Rhythm:** Tight 4 px base grid (`4px`, `8px`, `12px`, `16px`, `18px`). Intra-control gaps sit at `4px–8px`; bar padding and stage insets sit at `12px–18px`.

### Named Rules
**The Unobstructed Stage Rule.** Keep all persistent controls docked to the outer rail, top bar, right drawer, or single bottom voice strip. Never stack floating telemetry cards over the center of the 3D robot or floor arcs; the only center-stage overlay is the compact projected obstacle clearance tag (`stage-dist-tag`).

## Elevation & Depth

Microduck Live is **flat by default** across all structural chrome and uses light, cool-tinted ambient shadows strictly for floating overlays positioned over the 3D stage. Structural zones (top bar, right drawer, skill cards, inputs) never cast drop shadows; separation comes from `1px solid` cool hairlines (`#d8dee4`) and the tonal step from `#ffffff` chrome to `#e3e6e8` stage stone.

In the 3D viewport itself, depth comes from soft studio daylight lighting (`HemisphereLight` + warm directional key casting a `1024×1024` `PCFSoftShadowMap` onto a `ShadowMaterial` floor at `0.16` opacity) rather than artificial glow.

### Shadow Vocabulary
- **Floating Stage Chrome** (`box-shadow: 0 4px 16px rgba(20, 28, 38, 0.08), 0 1px 3px rgba(20, 28, 38, 0.06)`): Applied to the camera presets bar, floating bottom voice bar, and stage alert banner over the 3D cyclorama.
- **Active Segmented Thumb** (`box-shadow: 0 1px 2px rgba(20, 28, 38, 0.1)`): Subtle lift on the selected option inside a recessed segmented control.
- **Projected 3D Distance Tag** (`box-shadow: 0 2px 6px rgba(20, 28, 38, 0.1)`): Keeps the live clearance callout legible over floor axes and shadows.
- **ToF Readout Badge** (`box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28)`): Grounds the white distance readout pill over the dark `#263547` ToF sensor grid.
- **Latched E-STOP Ring** (`box-shadow: 0 0 0 3px rgba(201, 42, 42, 0.28)`): Persistent crimson halo signaling that emergency stop is actively latched.
- **Listening Voice Ring** (`box-shadow: 0 0 0 3px rgba(201, 42, 42, 0.24)`): Active crimson halo on `Push to Talk` while microphone capture is open.

### Named Rules
**The Flat-Chrome Rule.** Docked panels, cards, inputs, and buttons sit flat at rest. Reserve drop shadows exclusively for elements floating over the 3D stage or active segmented thumbs.

## Shapes

The form language pairs precision technical corners with pill capsules reserved strictly for state indicators, switches, and selectable skill tags:

- **Sharp-Micro Badges (`4px`–`5px`):** Inline status tags (`UNAPPROVED · SIM ONLY` at `4px`) and projected numeric callouts (`stage-dist-tag`, `tof-badge` at `5px`).
- **Small Interactive Controls (`6px`):** Status pills, quick-action chips, segmented inner buttons, camera preset buttons, and compact operator reset inputs.
- **Primary Controls & Cards (`8px`):** Primary CTA, `E-STOP`, outline buttons, command input, wake pill, segmented control tracks, floating camera bar, alert banners, ToF canvas frame, and skill detail cards.
- **Rail & Bar Containers (`10px`–`12px`):** Left rail tab buttons (`10px`) and the floating bottom voice bar (`12px`).
- **Full Capsules (`999px`):** `REC` indicator pill, toggle switch tracks, range slider tracks, and skill selector chips (dashed border for preview-only skills).

All icons are custom, stroke-consistent inline SVGs (`stroke-width: 1.6–1.8`, round caps and joins) at `20px` in the rail, `16px` in primary actions, and `14px` in compact camera controls.

## Components

Controls feel crisp, immediate, and instrument-grade—short `80ms–140ms ease-out` transitions with zero spring bounce and universal `2px solid #c84b0e` (`2px` offset) `:focus-visible` outlines.

### Buttons
- **Shape:** Standard rounded rectangles (`8px` radius for primary, outline, and E-STOP; `6px` for compact quick-command buttons).
- **Primary (`Push to Talk`):** `signal-orange-btn` (`#c84b0e`) fill, white bold 14 px label + 16 px mic SVG, `38px` height, `0 16px` padding. Hover darkens to `#b24009`. While listening, shifts to `safety-crimson` (`#c92a2a`) with a 3 px crimson halo.
- **Emergency (`E-STOP`):** `safety-crimson` (`#c92a2a`) fill, white bold 13.5 px uppercase label (`+0.03em`), `36px` height, `0 16px` padding. Hover darkens to `#ad2121`; latched state adds a 3 px crimson ring.
- **Outline (`Reset`, `Clear E-STOP`, `Close Voice Session`):** White fill, `1px solid #c5ced7` border, `ink-primary` 600 weight, `36px` height (`30px` for `.btn-sm`). Hover tints to `surface-subtle` (`#f4f6f8`) with `#aeb9c5` border.
- **Quick Commands (`Walk`, `Bow`, `Turn L`, `Stop`):** Compact `32px` height, `0 10px` padding, `6px` radius, `1px solid #c5ced7` border on white.

### Segmented Controls & Toggles
- **Segmented Track (`Local Intent | Gemini`, `Three.js WebGL2 | Server MJPEG`):** `surface-subtle` (`#f4f6f8`) fill, `1px solid #d8dee4` border, `8px` radius, `3px` padding. Active button flips to white with `ink-primary` text and subtle `0 1px 2px` elevation.
- **Toggle Switches (`Hey duck`, `Obstacle`, settings):** `34px × 20px` pill track (`#c8d1dc` off, `signal-orange` `#e85d1a` on) with a `16px` white circular thumb sliding `14px` (`140ms ease-out`). The `Hey duck` wake control embeds this track inside a `38px` `signal-orange-tint` pill with `signal-orange-border`.

### Chips & Status Pills
- **Skill Chips:** `999px` pill, `2px 9px` padding, `12px` semibold text, `1px solid #c5ced7` border on white. Active policy shifts to `signal-orange-tint` fill, `signal-orange` border, and `signal-orange-btn` text. Unapproved simulation previews add a dashed border (`border-style: dashed`) and `(SIM)` suffix.
- **REC Pill:** `999px` pill (`4px 10px`) with a `7px` status dot. Idle (`OFF`) uses `surface-subtle` + `#8c96a3` dot; live (`REC`) shifts to `safety-crimson-tint` + crimson border/text + pulsing crimson dot (`1.4s ease-in-out infinite`); fault (`FAULT`) shifts to amber tint (`#fff5e6`) + `#c85c00` dot.
- **Status Pill (`50 Hz · standing`):** `6px` radius, `4px 10px`, tabular 13 px text. Default `surface-subtle` (stays neutral during normal standing regardless of ToF zone); `is-warn` (REC LED fault) switches to orange tint; `is-danger` (`E-STOP` or fallen) switches to crimson tint.

### Cards / Containers
- **Skill Detail Cards (Skills Drawer):** White fill, `1px solid #d8dee4` border, `8px` radius, `9px 10px` padding, `4px` vertical flex gap, completely flat.
- **Floating Stage Alert:** Top-right floating card (`max-width: 390px`), white fill, `1px solid #f3c4c4` border, `8px` radius, `10px 14px` padding, floating stage shadow. Reveals an inline operator-name input + `Clear E-STOP` row when E-STOP is latched.

### Inputs & Sliders
- **Command Input:** `38px` height, `0 12px` padding, `8px` radius, `1px solid #c5ced7` border on white, `ink-muted` placeholder, `signal-orange-btn` caret, `2px` orange focus outline.
- **Obstacle Range Slider:** `5px` pill track with live linear gradient fill (`signal-orange` up to `--slider-pct`, `#d8dee4` remainder) and a `16px` white circular thumb ringed by `2px solid #e85d1a`.

### Navigation
- **Left Icon Rail:** `71px` deep `rail-slate` (`#273444`) strip housing the 36×32 Microduck SVG mark, a `44px × 1px` translucent hairline (`rgba(255, 255, 255, 0.1)`), four vertical `56px × 58px` icon+label tabs (`Stage`, `Skills`, `Safety`, `Audit`, `10px` radius), and a bottom-aligned settings icon button. Active tab fills with `rail-slate-active` (`#364659`), white text, and `#f38850` icon stroke. Collapses into a sticky bottom bar on `<= 960px` viewports.
- **Camera Preset Bar:** Top-left floating white bar (`4px` padding, `8px` radius, floating shadow) with four `14px`-icon preset buttons (`Follow`, `Front`, `Side`, `Orbit`); active preset uses `signal-orange-tint` fill and `signal-orange-btn` text.

### Signature Components
- **8×8 ToF Depth Readout:** Fixed `226 / 182` aspect-ratio `tof-slate` (`#263547`) instrument frame (`6px` padding, `8px` radius, `#1e2a38` border) rendering a crisp, un-blurred `8×8` CSS grid (`rgba(186, 206, 228, 0.16)` cell dividers). Live cells illuminate from muted ice-blue (`>450 mm`) to bright near-white (`<=220 mm`) strictly by distance, overlaid by a single floating white tabular distance badge (`Clear` or `NNN mm`) and paired with a `Clear` / `SLOW` / `STOP` header status label.
- **Floating Bottom Voice Bar:** Anchored `14px` above the stage floor (`12px` radius, `10px 12px 8px` padding, floating shadow), combining `Push to Talk`, `Hey duck` wake pill, expanding command input, and four one-click quick buttons (`Walk`, `Bow`, `Turn L`, `Stop`) above a single live `Last:` status caption.

## Do's and Don'ts

### Do:
- **Do** keep `REC`, active backend (`Local Intent` vs. `Gemini`), posture/Hz status, and `E-STOP` permanently visible in the top bar without requiring drawer switching.
- **Do** use `signal-orange-btn` (`#c84b0e`) rather than raw `signal-orange` (`#e85d1a`) whenever orange carries text or renders as text on white or tinted backgrounds.
- **Do** apply `font-variant-numeric: tabular-nums` to every streaming metric, timer, and millimeter readout.
- **Do** render every unapproved simulation skill with a dashed chip border and an explicit `UNAPPROVED · SIM ONLY` caution badge.
- **Do** separate docked studio surfaces with `1px solid #d8dee4` hairlines and keep them flat, reserving shadows for stage-floating bars and callouts.

### Don't:
- **Don't** introduce dark-mode cockpit themes, neon grids, or frosted-glass (`backdrop-filter`) overlays over the daylight mineral-stone stage.
- **Don't** use `safety-crimson` (`#c92a2a`) for non-safety actions or decorative highlights; crimson must remain an unambiguous emergency, recording, or hard-stop signal.
- **Don't** inject HTML strings via `innerHTML` for audit entries, skills, or telemetry—construct all dynamic DOM nodes with `document.createElement` and `textContent`.
- **Don't** hide fail-closed REC faults or latching E-STOP banners behind dismissible toasts; E-STOP clears only through explicit operator-name reset.
- **Don't** add extra display fonts, emoji icons, or decorative eyebrows above panel headings; stay within `Cabin` and custom inline stroke SVGs.
