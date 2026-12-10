// SPDX-License-Identifier: MIT
#include "belief_updater.h"

namespace jieqi {

BeliefUpdater::BeliefUpdater(const Rules& rules, Player viewer,
                             CapturePolicy policy)
    : rules_(rules) {
  b_.viewer = viewer;
  b_.policy = policy;
  b_.ply = 0;
  finalize_constraints(b_, rules_);
}

void BeliefUpdater::observe(const PublicRecord& rec,
                            PieceType privately_learned) {
  ingest_record(b_, rules_, rec, privately_learned);
  finalize_constraints(b_, rules_);
}

}  // namespace jieqi
