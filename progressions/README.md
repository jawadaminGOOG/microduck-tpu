# Microduck Training Progression Gallery

This gallery documents how reinforcement-learning policies for the Pollen Robotics Microduck emerge from scratch on Google Cloud TPU v7x with TorchTPU. Every animation pairs three real milestone checkpoints from the same training run side by side—initial untrained weights, an intermediate checkpoint, and the converged final policy—evaluated offline in full-mesh CPU MuJoCo with the exact mixed five metal-gear and ten plastic-gear BAM M6 actuator model.

Across both core locomotion and the declarative trick library, training follows a consistent three-stage arc: early random policies collapse onto the floor within one to two seconds, mid-run checkpoints learn to stay upright while partially shaping the target pose or stride, and final checkpoints settle into low-drift postures with clean unwind transitions back to neutral stand.

## Core Locomotion & Greeting

### Walk Locomotion
![Walk Locomotion Training Progression](walk_progression.gif)

*Trained with eight-core distributed PPO to 1,600 iterations: the initial policy collapses at 0.88 s, the 200-iteration checkpoint holds balance with a wide early waddle, and the final checkpoint cuts peak body tilt from 5.7° down to 4.5° across a steady forward stride.*

### Greeting Bow
![Greeting Bow Training Progression](greeting_bow_progression.gif)

*Trained with eight-core distributed PPO to 800 iterations: iteration 100 learns the forward bow but stalls during the return to stand, whereas iteration 800 holds a 19.3° bow and unwinds cleanly to neutral with 1 mm horizontal drift.*

### Upright Running (Warm-Started)
![Upright Running Training Progression](running_progression.gif)

*Warm-started from the converged walking actor and fine-tuned on one Cloud TPU v7x core for 600 iterations with reset exploration noise: iteration 1 stumbles sideways under fresh noise, iteration 150 reaches a brisk 0.35 m/s jog at 6.8° tilt, and iteration 600 sprints 1.11 m at 0.38–0.39 m/s with 5.1° peak tilt and zero servo floor contacts.*

## Expressive Skill Library

Each trick below trains on a single Cloud TPU v7x core in roughly 19 minutes (600 PPO iterations, 512 parallel environments, 7.37 million simulation steps) from a declarative JSON reward specification, with eight independent skills sweeping in parallel on one four-chip host.

### Curious Tilt
![Curious Tilt Training Progression](curious_tilt_progression.gif)

*Early training collapses at 1.10 s, iteration 150 establishes a mild head turn while keeping the torso upright, and iteration 600 sharpens both head yaw and lateral head roll to a crisp inquisitive tilt at 3.3° peak body tilt.*

### Deep Bow
![Deep Bow Training Progression](deep_bow_progression.gif)

*Iteration 150 reaches a partial 16.7° forward bow with an incomplete return, while iteration 600 deepens trunk pitch to 19.8° (lowering beak height to 15.2 cm) and snaps cleanly back to neutral stand.*

### Happy Crouch
![Happy Crouch Training Progression](happy_crouch_progression.gif)

*After collapsing backward on iteration 1, the policy drops to target crouch height by iteration 150 with 6.2° torso wobble and tightens by iteration 600 to a rock-steady 2.8° tilt and 1 mm drift.*

### Owl Look
![Owl Look Training Progression](owl_look_progression.gif)

*Moving from an immediate collapse at 0.78 s to a wide early turn at iteration 150, iteration 600 smooths out torso sway from 3.9° down to 2.6° while holding a level head sweep and clean unwind.*

### Proud Duck
![Proud Duck Training Progression](proud_duck_progression.gif)

*Iteration 150 learns a stable neutral stand with the beak angled slightly downward; by iteration 600, the policy lifts its chin and extends the neck upright at 1.8° peak body tilt.*

### Shy Peek
![Shy Peek Training Progression](shy_peek_progression.gif)

*Starting from an upright but unresponsive neutral pose on iteration 1, the policy develops a modest side glance by iteration 150 and deepens both forward tuck and lateral peek by iteration 600 while recovering smoothly to neutral.*

### Side Lean
![Side Lean Training Progression](side_lean_progression.gif)

*After tipping over at 2.24 s on iteration 1, the duck learns a tentative lateral lean at iteration 150 and refines both body roll and counter-balanced head tilt by iteration 600 with 5 mm total floor drift.*

### Squat
![Squat Training Progression](squat_progression.gif)

*Iteration 150 bends into a shallow 10.5 cm crouch with 4.6° body sway, whereas iteration 600 drops deeper to 9.7 cm trunk height while cutting peak body tilt in half to 2.3° and returning cleanly to stand.*

### Stargaze
![Stargaze Training Progression](stargaze_progression.gif)

*At iteration 150 the duck stands upright looking straight ahead; by iteration 600 it pitches its neck and head upward toward the ceiling at 2.2° peak body tilt and lowers back to level on unwind.*

---

<details>
<summary>Reference: Full-Mesh CPU MuJoCo Telemetry & Reproduction</summary>

All progression reels above were rendered offline at 10 fps (1.0x real-time playback) on unmodified full-mesh MuJoCo geometry using the exact BAM M6 actuator model. No checkpoint frames were cherry-picked across separate seeds; each three-panel strip uses checkpoints from a single training run. Dynamic forward running was warm-started from the converged walking actor (fresh critic and optimizer, reset exploration noise) to bypass the from-scratch standstill-versus-faceplant local optimum.

| Skill | Training Scope | Early Milestone | Mid Milestone | Final Milestone | Final Peak Tilt | Final Drift |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| Walk | 8-core DDP | Iter 1 (fell @ 0.88 s) | Iter 200 (5.7° tilt) | Iter 1600 | 4.5° | 0.378 m stride |
| Greeting Bow | 8-core DDP | Iter 1 (fell @ 0.94 s) | Iter 100 (partial unwind) | Iter 800 | 19.3° | 0.001 m |
| Upright Running | 1-core Warm-Start | Iter 1 (stumble, fell) | Iter 150 (0.35 m/s jog) | Iter 600 | 5.1° | 1.112 m sprint |
| Curious Tilt | 1-core Factory | Iter 1 (fell @ 1.10 s) | Iter 150 (mild tilt) | Iter 600 | 3.3° | 0.005 m |
| Deep Bow | 1-core Factory | Iter 1 (fell @ 1.06 s) | Iter 150 (16.7° bow) | Iter 600 | 19.8° | 0.001 m |
| Happy Crouch | 1-core Factory | Iter 1 (fell @ 1.48 s) | Iter 150 (6.2° wobble) | Iter 600 | 2.8° | 0.001 m |
| Owl Look | 1-core Factory | Iter 1 (fell @ 0.78 s) | Iter 150 (3.9° sway) | Iter 600 | 2.6° | 0.003 m |
| Proud Duck | 1-core Factory | Iter 1 (fell @ 0.80 s) | Iter 150 (neutral stand) | Iter 600 | 1.8° | 0.006 m |
| Shy Peek | 1-core Factory | Iter 1 (neutral stand) | Iter 150 (early peek) | Iter 600 | 11.2° | 0.003 m |
| Side Lean | 1-core Factory | Iter 1 (fell @ 2.24 s) | Iter 150 (mild lean) | Iter 600 | 5.3° | 0.005 m |
| Squat | 1-core Factory | Iter 1 (fell @ 1.08 s) | Iter 150 (shallow squat) | Iter 600 | 2.3° | 0.002 m |
| Stargaze | 1-core Factory | Iter 1 (fell @ 2.42 s) | Iter 150 (forward look) | Iter 600 | 2.2° | 0.004 m |

To export periodic milestone snapshots during a trick-factory sweep (with optional actor warm-starting from a base walking checkpoint), pass `--export-every-iters` and `--init-from-ckpt`:

```bash
python3 scripts/run_trick_factory.py sweep \
  --device tpu --num-candidates 8 --num-cores 8 --num-envs 512 --max-iters 600 \
  --init-from-ckpt gs://<bucket>/runs/walk/ckpt --init-noise-std 0.30 \
  --export-every-iters 150 \
  --export-root gs://<bucket>/runs/trick_factory
```

</details>
