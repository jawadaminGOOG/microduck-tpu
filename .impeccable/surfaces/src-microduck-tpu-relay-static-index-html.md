---
version: 1
slug: "src-microduck-tpu-relay-static-index-html"
primary_target: "src/microduck_tpu/relay/static/index.html"
related_targets: ["src/microduck_tpu/relay/static/styles.css","src/microduck_tpu/relay/static/app.js"]
---

# Surface Brief — Microduck Live (`src/microduck_tpu/relay/static/index.html`)

- **Scope & mode:** Single-screen desktop-first `operate` web console (responsive down to 390 px mobile) served from `http://localhost:8765` over loopback or SSH tunnel.
- **Audience & job:** Robotics builder and live-demo viewers testing and demonstrating TPU-trained Microduck ONNX policies via voice (push-to-talk or `"hey duck"` wake toggle), typed text, and skill chips against full-mesh CPU MuJoCo + mixed BAM M6 + onboard `SafetySupervisor`.
- **Proof & constraints:** Live 17-body Three.js WebGL2 viewport (39 unique meshes loaded once from the compiled MuJoCo model; opt-in `?renderer=mjpeg` EGL fallback), zero vendored CC BY-NC-SA 4.0 meshes or `three` JS blobs in git, strict CSP + zero `innerHTML`, honest labeling (`Local Intent` deterministic router vs opt-in turn-based `Gemini` chat, browser Web Speech API note, `UNAPPROVED · SIM ONLY` for preview candidates), latching `E-STOP` requiring operator name to reset, fail-closed `REC` LED with fault-injection toggle.
- **Memorable moment:** Speaking `"walk forward"` and watching the real 39-mesh duck stride across the printed-scale daylight cyclorama until the live 8×8 ToF grid lights up and the 220 mm STOP arc halts it cleanly in front of the terracotta obstacle block.
- **Unresolved / deferred:** Physical robot deployment, GPIO REC LED, under-13/COPPA review before live child mic/camera use, full-duplex Gemini Live WebSocket.

## Direction contract

**THESIS:** A bright industrial-design model studio where the live 3D Microduck and its real-time safety envelope own the frame. It refuses the dark neon-grid robotics cockpit and floating-glass telemetry clutter.

**OWN-WORLD:** Deep slate-blue left navigation rail (`#273444`), crisp white top bar and right drawer (`#FFFFFF`) separated by 1 px cool-stone hairlines (`#D8DEE4`), seamless mineral-stone cyclorama stage (`#E3E6E8` to `#F2F4F5`) with printed metric floor rulers, signal-orange primary action and SLOW threshold (`#E85D1A`, darkened where needed for ≥4.5:1 button text contrast), and safety-crimson `E-STOP`, `REC`, and 220 mm STOP arc (`#C92A2A`).

**STORY:** The operator immediately sees whether the session is recording, which backend is active, the duck's live posture, and its clearance to any obstacle. They speak or type a command, watch the duck move in sync with the 8×8 ToF readout and audit trail, and trust that every command is bounded onboard.

**FIRST VIEWPORT:** Approved comp `model-pick.png` (Layout 1: Rail + Right Drawer): slim `#273444` left icon rail (duck mark, `Stage`, `Skills`, `Safety`, `Audit`, settings gear), white top bar (`Microduck Live`, `Local Intent | Gemini` toggle, `REC` pill + elapsed/cap timer, `50 Hz · standing` pill, `Reset`, `E-STOP`), central ~72% daylight 3D stage with top-left `Follow | Front | Side | Orbit` pill, floor scale axes, `220 mm STOP` and `450 mm SLOW` arcs, live distance dimension line, terracotta obstacle block, and floating bottom voice bar anchored by the orange `Push to Talk` button, `Hey duck` toggle, command input, and `Walk / Bow / Turn L / Stop` buttons; docked ~24% white right drawer (`Telemetry & Control`, `8×8 ToF` crisp grid, `Obstacle` toggle + slider, `Motion` tabular rows, `Skills` chips, `Audit` feed).

**FORM:** Daylight Model Studio (`model-pick`, ranked #1 grounded candidate / Impeccable's Pick, approved as Layout 1 `comp-1-rail-drawer` in the 3-option comp round), seed key `ea1e4450`.

**FINISH:** unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
