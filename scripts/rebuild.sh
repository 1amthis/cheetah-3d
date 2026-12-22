#!/bin/bash
# Full rebuild from the scripts: mesh, rig, texture layout, fur, coat, contact shade, Blender file, clips, web model. No reference photo needed. rebuild.sh [coat size]
set -e; cd "$(dirname "$0")"; size=${1:-4096}; step() { local t=$SECONDS; "${@:2}" > "${TMPDIR:-/tmp}/cheetah_step.txt" 2>&1 || { cat "${TMPDIR:-/tmp}/cheetah_step.txt"; echo "FAILED: $1"; exit 1; }; echo "$((SECONDS-t)) s  $1"; }
step "mesh (m2/build.py)" python m2/build.py
step "rig, weights, corrective shapes (m2/rig.py)" python m2/rig.py
step "texture layout (m2b/uvmap.py)" python m2b/uvmap.py
step "fur direction, length, spots (m2b/field.py)" python m2b/field.py
step "coat texture (m2b/coat.py $size)" python m2b/coat.py $size
step "contact shade (m2b/ao.py)" python m2b/ao.py
step "Blender file and model (m2b/export2b.py $size)" python m2b/export2b.py $size
step "clips (m3/clips.py)" python m3/clips.py idle look walk trot gallop stalk sit sit_idle up_sit lie lie_idle up_lie
step "changes of gait (m3/clips.py)" python m3/clips.py idle_walk walk_idle walk_trot trot_walk trot_gallop gallop_trot walk_stalk stalk_walk stalk_gallop
step "clips into the web model (m3/addclips.py)" python m3/addclips.py
