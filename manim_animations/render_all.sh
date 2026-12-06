#!/usr/bin/env bash
# Render every scene to MP4 (1080p30) and GIF (960 px, 15 fps).
#   ./render_all.sh            -> all scenes, high quality
#   QUALITY=l ./render_all.sh  -> quick 480p preview
#   ./render_all.sh s05_simplex.py   -> only the given file(s)
set -euo pipefail
cd "$(dirname "$0")"
Q=${QUALITY:-h}
GIF_W=${GIF_WIDTH:-960}
GIF_FPS=${GIF_FPS:-15}
mkdir -p output/mp4 output/gif

declare -A SCENES=(
  [s01_landscape.py]=Landscape
  [s02_fsd.py]=FSD
  [s03_genetic.py]=GeneticAlgorithm
  [s04_ego.py]=EGO
  [s05_simplex.py]=Simplex
  [s06a_mma_asymptotes.py]=MMAAsymptotes
  [s06b_mma_constraint.py]=MMAConstraint
  [s06c_gradient_methods.py]=GradientMethods
  [s07_kkt.py]=KKT
  [s08_simp.py]=SIMP
  [s09_filters.py]=Filters
  [s10_mbb_convergence.py]=MBBConvergence
  [s11_adjoint.py]=Adjoint
  [s12_race.py]=Race
  [s13_direct.py]=Direct
  [s14_density.py]=Density
  [s15_level_set.py]=LevelSet
  [s16_feature_based.py]=FeatureBased
)
FILES=("$@")
[ ${#FILES[@]} -eq 0 ] && FILES=($(printf "%s\n" "${!SCENES[@]}" | sort))

for f in "${FILES[@]}"; do
  scene=${SCENES[$f]}
  base=${f%.py}
  echo "=== $base ($scene)"
  manim -q"$Q" --media_dir media "$f" "$scene" >/dev/null
  mp4=$(ls -t media/videos/"$base"/*/"$scene".mp4 | head -1)
  cp "$mp4" "output/mp4/$base.mp4"
  ffmpeg -v error -y -i "output/mp4/$base.mp4" \
    -vf "fps=$GIF_FPS,scale=$GIF_W:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
    -loop 0 "output/gif/$base.gif"
  ls -lh "output/mp4/$base.mp4" "output/gif/$base.gif" | awk '{print "   ", $5, $9}'
done
