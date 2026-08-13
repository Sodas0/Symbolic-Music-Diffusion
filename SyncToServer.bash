rsync -avzP --size-only \
  --exclude='data/aria-midi-v1-deduped-ext/' \
  --exclude='data/aria-midi-v1-deduped-ext.tar.gz' \
  --exclude='data/aria-partitioned/' \
  --exclude='data/aria-standardized/' \
  --exclude='data/aria-text/' \
  --exclude='data/manual_review_data/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  ./ tassini@access.engr.oregonstate.edu:/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project

