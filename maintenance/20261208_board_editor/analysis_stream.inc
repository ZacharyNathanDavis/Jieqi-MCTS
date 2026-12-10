  bool ui_continuous_=false;
  std::string ui_stop_path_;
  std::chrono::steady_clock::time_point ui_started_,ui_last_emit_;
  void ui_start() {
    const char* mode=std::getenv("JIEQI_UI_CONTINUOUS");
    const char* path=std::getenv("JIEQI_UI_STOP_FILE");
    ui_continuous_=mode&&std::string_view(mode)=="1";
    ui_stop_path_=path?path:"";
    if(ui_continuous_&&ui_stop_path_.empty())throw std::invalid_argument("Continuous analysis needs a stop signal path");
    ui_started_=ui_last_emit_=std::chrono::steady_clock::now();
  }
  bool ui_stop() const {return ui_continuous_&&std::filesystem::exists(ui_stop_path_);}
  bool ui_update_due() const {return ui_continuous_&&std::chrono::duration<double>(std::chrono::steady_clock::now()-ui_last_emit_).count()>=.5;}
  void ui_emit(bool final=false) {
    if(!ui_continuous_)return;
    ui_last_emit_=std::chrono::steady_clock::now();
    begin_recursive_q_workspace(nodes_.size());
    int total=0;for(const auto& move:root_moves_)total+=root_->edges.at(move_key(move)).N;
    std::printf("uianalysis {\"seconds\":%.3f,\"simulations\":%d,\"node_count\":%llu,\"final\":%s,\"candidates\":[",
      std::chrono::duration<double>(ui_last_emit_-ui_started_).count(),total,(unsigned long long)nodes_.size(),final?"true":"false");
    bool first=true;
    for(const auto& move:root_moves_) {
      const auto& edge=root_->edges.at(move_key(move));if(edge.N<=0)continue;
      const double q=cfg_.graph_recursive_q?recursive_edge_q(edge,root_->side,q_memo_,q_stack_):edge.Q();
      auto external=move.uci();external[1]=char('0'+9-(external[1]-'0'));external[3]=char('0'+9-(external[3]-'0'));
      std::printf("%s{\"move\":\"%s\",\"visits\":%d,\"q\":%.17g}",first?"":",",external.c_str(),edge.N,q);first=false;
    }
    std::printf("]}\n");std::fflush(stdout);
  }
