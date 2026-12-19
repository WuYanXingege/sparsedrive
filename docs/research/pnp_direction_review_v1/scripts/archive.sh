set -eu
export GIT_OPTIONAL_LOCKS=0
r=../SceneCoverage
pin=acd78a57898bd015c994b99d23c92de6d2450dc0
for i in folds_D.csv per_log.csv strict.csv;do git -C "$r" show "$pin:docs/research/pnp_dynamic_motion_v1/$i" >historical/$i;done
for i in 57a617a6fb0661913c662a57915287857ae251ef 54e08b9b87b6b99556ffde3dd6f0cf418a12cb75 e7f9a4001d15da455cd74ed94a0fdc653e1df450;do git -C "$r" merge-base --is-ancestor "$pin" "$i";git -C "$r" show --format='%H %P %s' --shortstat "$i";pin=$i;done
git -C "$r" diff --exit-code 54e08b9 e7f9a40 -- reproduction
(cd "$r/docs/research/pnp_scene_coverage_v1";sha256sum -c SHA256SUMS)
