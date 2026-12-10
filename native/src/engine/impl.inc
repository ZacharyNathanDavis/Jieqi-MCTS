  enum class RecentMode { Off,Observe,Record,Apply };
  RecentMode rv_mode_=RecentMode::Off;
  recent_root::Detector rv_detector_;
  recent_root::Verification rv_verification_;
  std::vector<int> rv_forced_counts_;
  std::optional<recent_root::Proposal> rv_pair_;
  std::optional<Move> rv_override_;
  std::chrono::steady_clock::time_point rv_started_,rv_deadline_;
  bool rv_attempted_=false,rv_testing_=false,rv_would_override_=false;
  int rv_slot_=-1,rv_queue_pair_=-1;
  std::array<uint64_t,64> rv_world_hashes_{};
  std::array<unsigned,64> rv_pair_masks_{};
  int64_t rv_detector_us_=0,rv_verify_us_=0;
  uint64_t rv_trigger_blocks_=0;
  uint64_t rv_first_trigger_n_=0,rv_last_trigger_n_=0;
  std::string rv_reason_="not_triggered";

  void rv_start() {
    const char* setting=std::getenv("JIEQI_ROOT_RECENT");
    // Default applies only on the accepted Graph/Chance configuration.
    // Explicit non-off requests retain the strict compatibility error below.
    const bool compatible=eval_.network_v2() && cfg_.worlds==1 &&
        cfg_.graph_recursive_q && !cfg_.graph_transposition_stop &&
        !cfg_.graph_reuse_evaluated && cfg_.temperature<=0;
    std::string name=setting?setting:(compatible?"apply":"off");
    if(name=="off")rv_mode_=RecentMode::Off;
    else if(name=="observe")rv_mode_=RecentMode::Observe;
    else if(name=="record")rv_mode_=RecentMode::Record;
    else if(name=="apply")rv_mode_=RecentMode::Apply;
    else throw std::invalid_argument("root recent requires off/observe/record/apply");
    if(rv_mode_!=RecentMode::Off && (!eval_.network_v2() || cfg_.worlds!=1 ||
        !cfg_.graph_recursive_q || cfg_.graph_transposition_stop || cfg_.graph_reuse_evaluated || cfg_.temperature>0))
      throw std::invalid_argument("root recent needs joint/worlds1/recursive-Q/no stop/no reuse/temp0");
    rv_detector_={};rv_verification_={};rv_forced_counts_.clear();rv_pair_.reset();rv_override_.reset();
    rv_attempted_=rv_testing_=rv_would_override_=false;rv_slot_=rv_queue_pair_=-1;
    rv_pair_masks_={};rv_world_hashes_={};rv_detector_us_=rv_verify_us_=0;
    rv_trigger_blocks_=rv_first_trigger_n_=rv_last_trigger_n_=0;rv_reason_="not_triggered";
  }
  recent_root::Snapshot rv_snapshot() {
    const auto started=std::chrono::steady_clock::now();
    if(rv_forced_counts_.empty())rv_forced_counts_.resize(root_moves_.size(),0);
    recent_root::Snapshot s;s.actions.resize(root_moves_.size());
    begin_recursive_q_workspace(root_moves_.size()*2+1);
    for(size_t i=0;i<root_moves_.size();++i) {
      const auto found=root_->edges.find(move_key(root_moves_[i]));
      if(found==root_->edges.end())continue;
      const auto& edge=found->second;
      const int normal=edge.N-rv_forced_counts_[i];
      if(normal<0)throw std::logic_error("root recent verification leaked into ordinary count");
      s.actions[i]={normal,edge.N?recursive_edge_q(edge,root_->side,q_memo_,q_stack_):0.};
      s.normal_n+=normal;
    }
    rv_detector_us_+=elapsed_us(started);return s;
  }
  recent_root::Snapshot rv_observe() {
    auto s=rv_snapshot();
    if(rv_detector_.observe(s) && rv_detector_.propose(s)) {
      ++rv_trigger_blocks_;if(!rv_first_trigger_n_)rv_first_trigger_n_=s.normal_n;
      rv_last_trigger_n_=s.normal_n;
    }
    return s;
  }
  bool rv_needs_drain(std::chrono::steady_clock::time_point deadline,int batch_start,int total) {
    if(rv_mode_==RecentMode::Off)return false;
    if(rv_testing_)return true;
    const auto normal=timing_.simulations;
    if(rv_detector_.blocks.empty() || normal-rv_detector_.blocks.back().normal_n>=512)(void)rv_observe();
    if(rv_mode_==RecentMode::Observe || rv_attempted_)return false;
    const bool tail=cfg_.movetime_ms>0
      ? std::chrono::steady_clock::now()>=deadline-std::chrono::milliseconds(32)
      : batch_start>=std::max(0,total-128);
    if(!tail)return false;
    const auto s=rv_snapshot();return rv_detector_.propose(s).has_value();
  }
  double rv_pair_gap() {
    auto s=rv_snapshot();return s.actions.at(rv_pair_->candidate).q-s.actions.at(rv_pair_->incumbent).q;
  }
  void rv_boundary(std::chrono::steady_clock::time_point deadline) {
    if(rv_testing_) {
      rv_verification_.check(rv_pair_gap());
      if(rv_verification_.rejected || rv_verification_.issued>=128 || std::chrono::steady_clock::now()>=rv_deadline_) {
        rv_testing_=false;
        rv_verify_us_=elapsed_us(rv_started_);
        rv_reason_=rv_verification_.rejected?"Q_reversed":"verification_finished";
      }
      return;
    }
    if(rv_attempted_)return;
    rv_attempted_=true;
    const auto s=rv_observe();rv_pair_=rv_detector_.propose(s);
    if(!rv_pair_){rv_reason_="proposal_disappeared_after_drain";return;}
    rv_started_=std::chrono::steady_clock::now();
    rv_deadline_=std::min(deadline,rv_started_+std::chrono::milliseconds(32));
    if(rv_started_>=rv_deadline_){rv_reason_="no_time";return;}
    rv_testing_=true;rv_reason_="verifying";
  }
  void rv_finish_verification_leaf(const PendingGraphLeaf& leaf) {
    if(leaf.rv_slot<0)return;
    if(!rv_pair_ || leaf.path.empty() || leaf.rv_pair<0 || leaf.rv_pair>=64)
      throw std::logic_error("root verification missing real path");
    const size_t action=leaf.rv_slot?rv_pair_->incumbent:rv_pair_->candidate;
    if(!(leaf.path.front().edge->move==root_moves_.at(action)))throw std::logic_error("root verification wrong forced action");
    ++rv_forced_counts_.at(action);++rv_verification_.completed.at(leaf.rv_slot);
    const unsigned mask=1u<<leaf.rv_slot;
    if(rv_pair_masks_[leaf.rv_pair]&mask)throw std::logic_error("duplicate verification pair completion");
    if(rv_pair_masks_[leaf.rv_pair] && rv_world_hashes_[leaf.rv_pair]!=leaf.rv_world_hash)
      throw std::logic_error("root verification worlds must be paired exactly");
    rv_world_hashes_[leaf.rv_pair]=leaf.rv_world_hash;rv_pair_masks_[leaf.rv_pair]|=mask;
  }
  static uint64_t rv_world_hash(const InitialWorld& world) {
    uint64_t h=1469598103934665603ULL;
    for(const auto& side:world.t)for(PieceType t:side){h^=uint64_t(pidx(t)+1);h*=1099511628211ULL;}
    return h;
  }
  void rv_finalize() {
    if(rv_mode_==RecentMode::Off)return;
    const auto s=rv_observe();const auto proposal=rv_detector_.propose(s);
    if(rv_pair_) {
      rv_verification_.check(rv_pair_gap());
      if(rv_testing_){rv_testing_=false;rv_verify_us_=elapsed_us(rv_started_);}
      const bool same=proposal && proposal->candidate==rv_pair_->candidate && proposal->incumbent==rv_pair_->incumbent;
      if(rv_verification_.passed() && same) {
        rv_would_override_=true;rv_reason_="passed";
        if(rv_mode_==RecentMode::Apply)rv_override_=root_moves_.at(rv_pair_->candidate);
      } else if(!rv_verification_.rejected)rv_reason_=rv_verification_.passed()?"final_proposal_changed":"incomplete_verification";
    }
    const uint64_t forced=rv_verification_.completed[0]+rv_verification_.completed[1];
    if(s.normal_n+forced!=timing_.simulations || forced>128 || forced!=uint64_t(rv_verification_.issued))
      throw std::logic_error("root recent real-work accounting failed");
    for(unsigned mask:rv_pair_masks_)if(mask && mask!=3) {
      rv_override_.reset();rv_would_override_=false;rv_reason_="unpaired_tail";
    }
    const char* mode=rv_mode_==RecentMode::Observe?"observe":rv_mode_==RecentMode::Record?"record":"apply";
    std::fprintf(stderr,"rootrecentonset first=%llu last=%llu\n",(unsigned long long)rv_first_trigger_n_,(unsigned long long)rv_last_trigger_n_);
    std::fprintf(stderr,"rootrecent {\"mode\":\"%s\",\"normal_n\":%llu,\"verify_candidate\":%d,\"verify_incumbent\":%d,\"issued\":%d,\"checkpoints\":%d,\"trigger_blocks\":%llu,\"attempted\":%s,\"passed\":%s,\"override\":%s,\"reason\":\"%s\",\"candidate\":\"%s\",\"incumbent\":\"%s\",\"detector_us\":%lld,\"verification_us\":%lld,\"final_gap\":%.17g}\n",
      mode,(unsigned long long)s.normal_n,rv_verification_.completed[0],rv_verification_.completed[1],rv_verification_.issued,
      rv_verification_.checkpoints,(unsigned long long)rv_trigger_blocks_,rv_attempted_?"true":"false",
      rv_would_override_?"true":"false",rv_override_?"true":"false",rv_reason_.c_str(),
      rv_pair_?root_moves_[rv_pair_->candidate].uci().c_str():"",rv_pair_?root_moves_[rv_pair_->incumbent].uci().c_str():"",
      (long long)rv_detector_us_,(long long)rv_verify_us_,rv_pair_?rv_pair_gap():0.);
  }
